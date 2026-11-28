/* ===========================================================================
   game.js —— 主控（第七个、也是最后一个加载）
   ===========================================================================
   前面六个模块各管一摊：
       config.js  常量        api.js     网络
       state.js   状态        ui.js      渲染
       dice.js    骰子动画    scenes.js  场景与立绘

   这个文件把它们串成一次完整的"回合"，并负责所有事件绑定：

      玩家输入行动
        → POST /api/game/roll        （快，毫秒级，拿真实点数）
        → 播骰子动画                 （把已知结果演成未知的过程）
        → POST /api/chat             （慢，几秒，让 NPC 用角色口吻讲出来）
        → GET  /api/game/state       （好感度 / 任务 / 线索）
        → 刷新界面

   ★ 一次回合 = 两次请求 + 一次动画，这是刻意的设计：
     见 dice.js 顶部对"为什么判定和对话要拆成两个接口"的说明。
   =========================================================================== */
(function (global) {
    'use strict';

    var CONFIG = global.MT.CONFIG;
    var TIMING = CONFIG.TIMING;
    var API = global.MT.API;
    var State = global.MT.State;
    var UI = global.MT.UI;
    var Dice = global.MT.Dice;
    var Scenes = global.MT.Scenes;

    function $(id) { return document.getElementById(id); }

    /* ===========================================================================
       一、整页缩放
       ===========================================================================
       把 html 的 font-size 设成「舞台宽度 ÷ 100」。
       因为所有 CSS 尺寸都写成 rem，于是 1rem 恰好等于舞台宽度的 1%，
       整个界面在任何窗口尺寸下都保持完全相同的构图（等比缩放），
       而不是"大屏上小得看不清、小屏上挤成一团"。

       ★★ 2026-10 修正：这里原先是 Math.max(8, w / 100)。
          问题是 #stage 当时没有最小宽度，窗口窄到一定程度后舞台还在继续缩，
          根字号却被 8px 卡住 —— 两者脱钩，画布不再是 100rem 宽，
          右侧那册古书直接被挤出屏幕外。
          更糟的是 8px 根字号下正文只有 7.2px，汉字根本不成形。

          现在 layout.css 给 #stage 定了 1300px 的最小宽度，
          所以 w/100 永远不会低于 13，#stage 也永远正好是 100rem 宽。
          这里的 13 是第二道保险，**必须和 layout.css 里 #stage 的
          最小宽度 ÷ 100 保持一致**，改一个就得改另一个。
       =========================================================================== */
    var ROOT_MIN_PX = 13;   // 根字号下限，对应 #stage 最小宽度 1300px

    function rescale() {
        var stage = $('stage');
        if (!stage) { return; }
        var w = stage.getBoundingClientRect().width;
        if (!w) { return; }
        document.documentElement.style.fontSize = Math.max(ROOT_MIN_PX, w / 100) + 'px';
    }

    /* ===========================================================================
       二、启动
       =========================================================================== */
    function boot() {
        Dice.init();

        // ★ 界面重绘的唯一触发点：状态一变就重画。
        //   有了它，runAction 里就不必在每一步手动调渲染 ——
        //   玩家说的话会立刻出现在对话框里，而不是等整轮跑完才一起冒出来。
        State.subscribe(function () {
            Scenes.updateActorHighlight();
            UI.renderAll();
        });

        bindEvents();
        rescale();

        var bootSub = $('boot-sub');

        // 先做健康检查：它能同时告诉我们"后端在不在"和"大模型能不能用"
        API.health().then(function (h) {
            State.set({
                connected: true,
                llmOk: h.llm_ok !== false,
                llmError: h.llm_error || '',
                mockMode: !!h.mock_mode
            }, true);

            if (!State.get().llmOk) {
                UI.setConnBanner('大模型当前不可用（' + (h.llm_error || '未知原因')
                    + '），NPC 会改用固定台词回应');
            }
            bootSub.textContent = '正在拾起人物志…';

            return API.listNpcs();
        }).then(function (npcs) {
            State.applyNpcList(npcs);
            bootSub.textContent = '正在铺开小镇地图…';
            return API.gameScenes(State.get().playerId);

        }).then(function (sceneData) {
            State.setScenes(sceneData.scenes || []);
            bootSub.textContent = '正在读取你的行囊…';
            return API.gameState(State.get().playerId);

        }).then(function (gameState) {
            State.applyGameState(gameState);

            // 默认从酒馆开始 —— 那里消息最灵通，是主线第一站
            var first = State.get().sceneId || 'tavern';
            var all = State.get().scenes;
            var ok = State.enterScene(first, true) || (all.length && State.enterScene(all[0].scene_id, true));
            if (!ok) {
                // 一个场景都没有：数据文件出问题了，但页面不该白屏
                State.pushLog({ kind: 'sys', text: '没有读到任何场景，请检查 data/scenes.json' });
            } else {
                var scene = State.getScene();
                State.pushLog({
                    kind: 'sys',
                    text: '迷雾小镇的夜刚刚开始。你站在' + scene.name + '。'
                });
                var actor = State.activeActor();
                if (actor) {
                    State.pushLog({
                        kind: 'npc',
                        name: actor.name,
                        text: actor.greeting || (actor.name + '抬眼看了你一下。')
                    });
                }
            }

            Scenes.renderSceneLayers(false);
            UI.renderMap();
            UI.renderAll();
            finishBoot();

        }).catch(function (err) {
            onFatal(err);
        });
    }

    function finishBoot() {
        var boot = $('boot');
        boot.classList.add('done');          // 触发淡出（0.6s）
        global.setTimeout(function () {
            // ★ 注意是 boot 自己隐藏，不是 boot.parentNode ——
            //   首屏遮罩的父节点就是 #stage，写成 parentNode 会把整个游戏画面一起藏掉，
            //   结果就是一整屏全黑、DOM 却完全正常（这个坑踩过一次）。
            if (boot.parentNode) { boot.style.display = 'none'; }
        }, 700);
    }

    /** 启动阶段就失败：把话说清楚，并给一个"重试"按钮，而不是白屏 */
    function onFatal(err) {
        var msg = (err && err.message) ? err.message : String(err);
        UI.setConnBanner(msg);
        $('boot-sub').textContent = '没能点亮灯火…';
        State.pushLog({ kind: 'sys', text: msg });
        State.setPhase('error', msg);
        UI.renderAll();
        finishBoot();
    }

    /* ===========================================================================
       三、一次回合
       =========================================================================== */
    function runAction(actionType, rawText) {
        var s = State.get();
        if (State.isBusy()) { return; }

        var npcId = s.activeNpcId;
        if (!npcId) {
            UI.toast('先选一个可以说话的人', 'bad');
            return;
        }

        var actor = State.describeNpc(npcId);

        // 行动文本：优先用玩家打的字；快捷按钮没打字时用一句模板兜底，
        // 这样"快捷行动"点一下就能真的发生点什么，而不是只弹提示
        var action = String(rawText || '').trim();
        if (!action && actionType && CONFIG.ACTIONS[actionType]) {
            action = CONFIG.ACTIONS[actionType].say.replace('{name}', actor.name);
        }
        if (!action) {
            UI.toast('请先说说你要做什么', 'bad');
            return;
        }

        // 顺手从这句话里把人名捞出来，让左下角名牌自动变成真名
        State.maybeLearnName(action);

        State.pushLog({ kind: 'player', text: action });
        $('act-input').value = '';
        State.setPhase('rolling');

        var playerId = s.playerId;
        // 流式回复会往这条日志里逐字追加，生命周期跨越多个 then，所以在函数级声明
        var npcEntry = null;

        API.roll({
            player_id: playerId,
            npc_id: npcId,
            action: action,
            // 快捷按钮明确指定类型；手打的就交给后端从文本识别（传 null 不传即可）
            action_type: actionType || null
        }).then(function (roll) {
            // ---- 第一段：骰子动画（拿到的是真实点数）----
            return Dice.play(roll).then(function () {
                return roll;
            });

        }).then(function (roll) {
            // 骰子播完之后，把这次判定记进对话流（玩家要能看到"发生了什么"）
            // note 形如「D20=16，好感度修正-2，合计14 对抗 难度12 → 普通成功」，
            // 后半句已经是 outcome_label 了，这里只取算式那一段，避免重复
            var mathPart = roll.note.indexOf('→') >= 0
                ? roll.note.split('→')[0].trim()
                : roll.note;
            State.pushLog({
                kind: 'sys',
                text: roll.action_label + '　' + mathPart,
                outcome: roll.outcome,
                outcomeLabel: roll.outcome_label
            });
            // 好感度飘字：在左侧对应那一行旁边 +5 / −2
            var delta = roll.affinity_delta;
            if (delta) {
                var row = document.querySelector('.aff-row[data-npc="' + npcId + '"]');
                UI.floatNumber(row, (delta > 0 ? '+' : '−') + Math.abs(delta),
                    delta > 0 ? 'up' : 'down');
            }

            // ---- 第二段：把判定结果交给 NPC，让他用角色口吻讲出来 ----
            // 关键点：发过去的是后端合成了点数与档位的 narration，
            // 所以这次判定会作为一个"事件"自然沉淀进 NPC 的记忆，
            // 下次对话他可能还会主动提起。
            State.setPhase('awaiting');

            // 流式对话：先推一条空日志，再逐 token 追加文字。
            // 这样玩家能立刻看到 NPC 开始说话，而不是等几秒后整段出现。
            npcEntry = { kind: 'npc', name: actor.name, text: '' };
            State.pushLog(npcEntry);

            return API.chatStream(playerId, npcId, roll.narration, {
                onToken: function (text) {
                    npcEntry.text += text;
                    State.notify();
                },
                onTool: function (tool) {
                    // 工具调用不打断剧情，只在控制台留痕，方便调试
                    if (global.console && console.debug) {
                        console.debug('[tool]', tool.name, tool.arguments, tool.status);
                    }
                }
            });

        }).then(function (chat) {
            // 流式结束时 done 事件里已经带完整 reply；兜底处理空回复
            if (!npcEntry.text) {
                npcEntry.text = (chat && chat.reply) ? chat.reply : '（对方沉默了一会儿。）';
                State.notify();
            }

            // ---- 第三段：同步玩法状态 ----
            // 场景解锁与线索解锁都依赖刚才的判定结果，所以这两件事都要重取
            return Promise.all([
                API.gameState(playerId),
                API.gameScenes(playerId)
            ]);

        }).then(function (results) {
            var gameState = results[0];
            var sceneData = results[1];

            var before = {};
            var oldScenes = State.get().scenes;
            for (var i = 0; i < oldScenes.length; i++) {
                before[oldScenes[i].scene_id] = oldScenes[i].unlocked !== false;
            }

            State.setScenes(sceneData.scenes || []);

            // 场景解锁提示：这是剧情推进的"大事件"，要显眼一点
            var all = State.get().scenes;
            for (var j = 0; j < all.length; j++) {
                if (all[j].unlocked !== false && before[all[j].scene_id] === false) {
                    UI.toast('新地点解锁：' + all[j].name, 'good', 4200);
                    State.pushLog({ kind: 'sys', text: '你可以前往 ' + all[j].name + ' 了' });
                }
            }

            var changes = State.applyGameState(gameState);

            // 线索解锁：面板里已经高亮，这里再用提示条点一下
            var fresh = changes.freshClues || [];
            for (var k = 0; k < fresh.length; k++) {
                UI.toast('获得线索：' + fresh[k].title, 'good', 3600);
            }

            UI.renderMap();
            Scenes.updateActorHighlight();
            UI.renderAll();

            // 结局：只在**刚刚**达成时弹一次，不要每回合都弹
            if (changes.endingJustAvailable && !State.get().endingShown) {
                State.set({ endingShown: true }, true);
                UI.showEnding(State.get().ending.text);
            }

            State.setPhase('idle');

        }).catch(function (err) {
            handleActionError(err);
        });
    }

    function handleActionError(err) {
        var msg = (err && err.message) ? err.message : String(err);
        State.pushLog({ kind: 'sys', text: '出了点问题：' + msg });
        State.setPhase('error', msg);
        UI.toast(msg, 'bad', 4200);
        if (!State.get().connected || (err && err.status === 0)) {
            UI.setConnBanner(msg);
        }
    }

    /* ===========================================================================
       四、切换场景
       =========================================================================== */
    function gotoTarget(sceneId) {
        var s = State.get();
        if (sceneId === s.sceneId) {
            closeMap();
            return;
        }
        if (!State.enterScene(sceneId, false)) {
            UI.toast('去不了 —— 那个地方还锁着', 'bad');
            return;
        }
        closeMap();
        Scenes.renderSceneLayers(true);

        var actor = State.activeActor();
        if (actor && actor.greeting) {
            State.pushLog({ kind: 'npc', name: actor.name, text: actor.greeting });
        }
        UI.renderAll();
    }

    function openMap() {
        UI.renderMap();
        $('map-overlay').classList.add('show');
    }

    function closeMap() {
        $('map-overlay').classList.remove('show');
    }

    /* ===========================================================================
       五、事件绑定
       =========================================================================== */
    function bindEvents() {
        // ---- 提交行动 ----
        $('btn-send').addEventListener('click', function () {
            runAction(null, $('act-input').value);
        });

        $('act-input').addEventListener('keydown', function (e) {
            if (e.key === 'Enter' && !e.isComposing) {   // isComposing：别在中文输入法选词时误触发
                e.preventDefault();
                runAction(null, $('act-input').value);
            }
        });

        // ---- 快捷行动 ----
        var quick = $('act-quick');
        quick.addEventListener('click', function (e) {
            var btn = e.target.closest ? e.target.closest('.btn') : null;
            if (!btn || btn.disabled) { return; }
            var type = btn.getAttribute('data-action');

            if (type === 'leave') {
                // "离开"不做判定 —— 它不是一个动作，而是一次转场
                openMap();
                return;
            }
            // 输入框里有字就用玩家的原话，只是把行动类型钉死在这个按钮上
            runAction(type, $('act-input').value);
        });

        // ---- 点击立绘切换对话对象 ----
        $('layer-actors').addEventListener('click', function (e) {
            var node = e.target.closest ? e.target.closest('.actor') : null;
            if (!node) { return; }
            if (State.isBusy()) { return; }
            var npcId = node.getAttribute('data-npc-id');
            if (!npcId || npcId === State.get().activeNpcId) { return; }
            State.setActiveNpc(npcId, true);
            Scenes.updateActorHighlight();
            UI.renderSpeaker();
            UI.renderAffinity();
            UI.renderControls();
            $('act-input').focus();
        });

        // ---- 点击好感度一栏也能切换对话对象 ----
        $('aff-list').addEventListener('click', function (e) {
            var row = e.target.closest ? e.target.closest('.aff-row') : null;
            if (!row || State.isBusy()) { return; }
            var npcId = row.getAttribute('data-npc');
            if (!npcId || npcId === State.get().activeNpcId) { return; }
            State.setActiveNpc(npcId, true);
            Scenes.updateActorHighlight();
            UI.renderSpeaker();
            UI.renderAffinity();
            UI.renderControls();
        });

        // ---- 地图 ----
        $('btn-map').addEventListener('click', openMap);
        $('btn-map-close').addEventListener('click', closeMap);

        $('map-grid').addEventListener('click', function (e) {
            var card = e.target.closest ? e.target.closest('.map-card') : null;
            if (!card) { return; }
            if (card.classList.contains('locked')) {
                UI.toast('还去不了 —— 先想办法解开它', 'bad');
                return;
            }
            gotoTarget(card.getAttribute('data-scene'));
        });

        // 点遮罩空白处关闭地图
        $('map-overlay').addEventListener('click', function (e) {
            if (e.target === $('map-overlay')) { closeMap(); }
        });

        // ---- 重置（两步确认，不用浏览器原生 confirm）----
        var resetArmed = false;
        var resetTimer = null;
        $('btn-reset').addEventListener('click', function () {
            var btn = $('btn-reset');
            if (!resetArmed) {
                resetArmed = true;
                btn.textContent = '确认重置？';
                UI.toast('再点一次，清空好感度 / 线索 / 判定记录（不会动 NPC 的记忆）', null, 3600);
                resetTimer = global.setTimeout(function () {
                    resetArmed = false;
                    btn.textContent = '重置';
                }, 3600);
                return;
            }
            global.clearTimeout(resetTimer);
            resetArmed = false;
            btn.textContent = '重置';

            API.gameReset(State.get().playerId).then(function (res) {
                UI.toast(res.message || '已重置', 'good', 3600);
                State.clearLog();
                return Promise.all([
                    API.gameState(State.get().playerId),
                    API.gameScenes(State.get().playerId)
                ]);
            }).then(function (results) {
                State.setScenes(results[1].scenes || []);
                State.applyGameState(results[0]);
                State.set({ endingShown: false }, true);
                UI.hideEnding();
                UI.renderMap();
                UI.renderAll();
            }).catch(function (err) {
                UI.toast('重置失败：' + err.message, 'bad', 4000);
            });
        });

        // ---- 结局横幅 ----
        $('btn-ending-close').addEventListener('click', function () {
            UI.hideEnding();
        });

        // ---- 连接提示条上的重试 ----
        $('btn-retry').addEventListener('click', function () {
            UI.setConnBanner('');
            location.reload();
        });

        // ---- 点击玩家名牌改名（用画面内的输入，不用浏览器原生 prompt）----
        // ★ 监听挂在 .player-card 上而不是 #player-name 上：
        //   改名时那个 span 会被替换成 input 再换回来，直接挂在元素上的监听器
        //   会随着元素一起消失。挂在不会变的父节点上（事件委托）就没这个问题。
        document.querySelector('.player-card').addEventListener('click', function (e) {
            if (!e.target || e.target.id !== 'player-name') { return; }
            startRename(e.target);
        });

        // ---- 窗口尺寸变化时重新算缩放 ----
        var resizeTimer = null;
        global.addEventListener('resize', function () {
            global.clearTimeout(resizeTimer);
            // 拖窗口时不要每一帧都重排，稍微等一下
            resizeTimer = global.setTimeout(rescale, 80);
        });

        // 字体加载完成后重新量一次 —— 字体没就位时量到的宽度会偏
        if (document.fonts && document.fonts.ready) {
            document.fonts.ready.then(rescale);
        }
    }

    /**
     * 就地改名：把名牌换成一个画面内样式的输入框，回车 / 失焦提交。
     * 刻意不用 window.prompt() —— 那是浏览器原生对话框，
     * 一弹出来满屏都是"网页味"，与整页的复古 RPG 画风断得太厉害。
     */
    function startRename(span) {
        var input = document.createElement('input');
        input.type = 'text';
        input.className = 'act-input';
        input.maxLength = 12;
        input.value = State.get().playerName;
        input.style.width = '9rem';
        input.style.padding = '0.12rem 0.4rem';
        input.style.fontSize = '0.9rem';

        span.replaceWith(input);
        input.focus();
        input.select();

        var done = false;
        function commit(keep) {
            if (done) { return; }      // blur 与 Enter 可能连着触发，只处理第一次
            done = true;
            var value = keep ? input.value : State.get().playerName;
            var next = UI.el('div', 'player-name', String(value || '').trim() || '无名旅人');
            next.id = 'player-name';
            next.title = '点击可以改名字';
            input.replaceWith(next);
            if (keep) { State.setPlayerName(value); }
        }

        input.addEventListener('blur', function () { commit(true); });
        input.addEventListener('keydown', function (e) {
            if (e.key === 'Enter') { e.preventDefault(); commit(true); }
            if (e.key === 'Escape') { e.preventDefault(); commit(false); }
        });
    }

    /* ===========================================================================
       六、入口
       =========================================================================== */
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', boot);
    } else {
        boot();
    }

    global.MT = global.MT || {};
    global.MT.Game = {
        runAction: runAction,
        openMap: openMap,
        closeMap: closeMap,
        gotoTarget: gotoTarget,
        rescale: rescale
    };
})(window);
