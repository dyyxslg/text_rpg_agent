/* ===========================================================================
   api.js —— 与后端的全部通信（第二个加载）
   ===========================================================================
   【设计原则】这个文件是前端里**唯一**碰网络的地方。
   其它模块只管拿数据、画界面，不关心 HTTP 细节。
   好处：以后要加缓存、要换协议、要打日志，只改这一个文件。

   【用到的接口】
     GET  /health                         健康检查（含 llm_ok：大模型能不能用）
     GET  /api/npcs                       NPC 列表（原有的接口，没改）
     POST /api/chat                       NPC 对话（完整响应）
     POST /api/chat/stream                NPC 对话（SSE 流式，逐 token）
     POST /api/game/roll                  掷骰判定（快，不调大模型）
     GET  /api/game/state/{player_id}     好感度 / 任务 / 线索
     GET  /api/game/scenes                场景与 NPC 归属
     POST /api/game/reset/{player_id}     重置玩法状态

   【错误处理】一律包装成 ApiError，带上 http 状态码与后端给的 detail，
   让上层能区分"后端没起来"（网络错误）和"后端说不行"（4xx/5xx）。
   这两种情况给玩家看的提示完全不同。
   =========================================================================== */
(function (global) {
    'use strict';

    var BASE = global.MT.CONFIG.API_BASE;

    /* -----------------------------------------------------------------------
       自定义错误
       ----------------------------------------------------------------------- */
    function ApiError(message, status, payload) {
        this.name = 'ApiError';
        this.message = message;
        this.status = status || 0;         // 0 表示网络层就失败了（没连上）
        this.payload = payload || null;
    }
    ApiError.prototype = Object.create(Error.prototype);
    ApiError.prototype.constructor = ApiError;

    /* -----------------------------------------------------------------------
       核心请求函数
       ----------------------------------------------------------------------- */
    function request(method, path, body, opts) {
        opts = opts || {};
        var url = BASE + path;
        var init = {
            method: method,
            headers: {},
            // 掷骰很快，但 /api/chat 要等大模型，给足超时
            signal: null
        };

        if (body !== undefined && body !== null) {
            init.headers['Content-Type'] = 'application/json';
            init.body = JSON.stringify(body);
        }

        // 超时控制：fetch 本身没有 timeout，用 AbortController 手动加
        var timeoutMs = opts.timeout || 120000;
        var timer = null;
        if (global.AbortController) {
            var ctrl = new global.AbortController();
            init.signal = ctrl.signal;
            timer = global.setTimeout(function () { ctrl.abort(); }, timeoutMs);
        }

        return global.fetch(url, init).then(function (resp) {
            if (timer) { global.clearTimeout(timer); }
            return resp.text().then(function (text) {
                var data = null;
                if (text) {
                    try { data = JSON.parse(text); } catch (e) { data = text; }
                }
                if (!resp.ok) {
                    var detail = (data && data.detail) ? data.detail : ('HTTP ' + resp.status);
                    if (typeof detail !== 'string') { detail = JSON.stringify(detail); }
                    throw new ApiError(detail, resp.status, data);
                }
                return data;
            });
        }).catch(function (err) {
            if (timer) { global.clearTimeout(timer); }
            if (err instanceof ApiError) { throw err; }
            if (err && err.name === 'AbortError') {
                throw new ApiError('请求超时（' + Math.round(timeoutMs / 1000) + ' 秒）', 0, null);
            }
            // fetch 直接抛 TypeError —— 通常是后端没启动或被防火墙挡了
            throw new ApiError('连不上后端 ' + (BASE || '(同源)') + '，请确认服务已启动', 0, null);
        });
    }

    /* -----------------------------------------------------------------------
       对外接口
       ----------------------------------------------------------------------- */
    var API = {
        ApiError: ApiError,
        base: BASE,

        /** 健康检查：拿 llm_ok / mock_mode，决定要不要在界面顶部挂提示条 */
        health: function () {
            return request('GET', '/health', null, { timeout: 8000 });
        },

        /** NPC 列表（原有接口） */
        listNpcs: function () {
            return request('GET', '/api/npcs', null, { timeout: 10000 });
        },

        /**
         * 与 NPC 对话（原有接口，字段一个没变）
         * @param {string} playerId
         * @param {string} npcId
         * @param {string} message
         */
        chat: function (playerId, npcId, message) {
            return request('POST', '/api/chat', {
                player_id: playerId,
                npc_id: npcId,
                message: message
            }, { timeout: 180000 });
        },

        /**
         * 与 NPC 流式对话（SSE）。
         *
         * 与 chat() 参数相同，区别是文字会一段段回调过来，
         * 玩家不用等整段生成完才看到回复。
         *
         * @param {string} playerId
         * @param {string} npcId
         * @param {string} message
         * @param {object} handlers {onMeta, onToken, onTool, onError}
         * @returns {Promise<object>} resolve 为 done 事件的完整数据
         */
        chatStream: function (playerId, npcId, message, handlers) {
            handlers = handlers || {};
            var url = BASE + '/api/chat/stream';
            var payload = {
                player_id: playerId,
                npc_id: npcId,
                message: message
            };

            // 老浏览器没有 ReadableStream 时退回普通接口
            if (!global.fetch || !global.TextDecoder) {
                return API.chat(playerId, npcId, message);
            }

            return global.fetch(url, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            }).then(function (resp) {
                if (!resp.ok) {
                    return resp.text().then(function (text) {
                        var detail = text || ('HTTP ' + resp.status);
                        try {
                            var parsed = JSON.parse(text);
                            detail = parsed.detail || detail;
                        } catch (e) { /* 非 JSON 错误体，保持原样 */ }
                        throw new ApiError(detail, resp.status, null);
                    });
                }
                if (!resp.body || !resp.body.getReader) {
                    return API.chat(playerId, npcId, message);
                }

                var reader = resp.body.getReader();
                var decoder = new global.TextDecoder('utf-8');
                var buffer = '';
                var finalData = null;

                function handleBlock(block) {
                    var eventName = '';
                    var dataLines = [];
                    block.split('\n').forEach(function (line) {
                        if (line.indexOf('event:') === 0) {
                            eventName = line.slice(6).trim();
                        } else if (line.indexOf('data:') === 0) {
                            dataLines.push(line.slice(5).trim());
                        }
                    });
                    if (!eventName) { return; }

                    var data = {};
                    try { data = JSON.parse(dataLines.join('\n')); } catch (e) { data = {}; }

                    if (eventName === 'token' && handlers.onToken) {
                        handlers.onToken(data.text || '');
                    } else if (eventName === 'meta' && handlers.onMeta) {
                        handlers.onMeta(data);
                    } else if (eventName === 'tool_call' && handlers.onTool) {
                        handlers.onTool(data);
                    } else if (eventName === 'done') {
                        finalData = data;
                    } else if (eventName === 'error') {
                        throw new ApiError(data.message || '流式对话失败', 500, data);
                    }
                }

                function pump() {
                    return reader.read().then(function (result) {
                        if (result.done) {
                            return finalData || {};
                        }
                        buffer += decoder.decode(result.value, { stream: true });
                        var parts = buffer.split('\n\n');
                        buffer = parts.pop();          // 最后一段可能不完整，留到下次
                        for (var i = 0; i < parts.length; i++) {
                            handleBlock(parts[i]);
                        }
                        return pump();
                    });
                }

                return pump();
            }).catch(function (err) {
                if (err instanceof ApiError) { throw err; }
                throw new ApiError('流式连接中断：' + (err && err.message ? err.message : err), 0, null);
            });
        },

        /**
         * 掷骰判定（纯规则，毫秒级）
         * @param {object} payload {player_id, npc_id, action, action_type?}
         */
        roll: function (payload) {
            return request('POST', '/api/game/roll', payload, { timeout: 20000 });
        },

        /** 玩法状态：好感度 / 任务 / 线索 / 结局 */
        gameState: function (playerId) {
            return request('GET', '/api/game/state/' + encodeURIComponent(playerId), null, { timeout: 20000 });
        },

        /** 场景与其中的 NPC；带 player_id 时会一并算出场景解锁情况 */
        gameScenes: function (playerId) {
            var path = '/api/game/scenes';
            if (playerId) { path += '?player_id=' + encodeURIComponent(playerId); }
            return request('GET', path, null, { timeout: 20000 });
        },

        /** 重置玩法状态（不碰记忆库） */
        gameReset: function (playerId) {
            return request('POST', '/api/game/reset/' + encodeURIComponent(playerId), null, { timeout: 20000 });
        }
    };

    global.MT = global.MT || {};
    global.MT.API = API;
})(window);
