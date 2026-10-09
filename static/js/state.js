/* ===========================================================================
   state.js —— 前端状态与订阅（第三个加载）
   ===========================================================================
   【为什么不直接把数据存在 DOM 里？】
   因为"数据"和"显示"混在一起之后，改一处界面就得重新读一遍 DOM，
   很容易出现"界面显示 A、实际状态是 B"的不一致。
   这里把状态单独收在一处，界面只从状态渲染 —— 想刷新界面就调 render()。

   【订阅机制】
   状态变了就通知所有订阅者。现在只有一个订阅者（ui.js 的重绘函数），
   但有了它，以后加"好感度条动画""音效"之类的东西不用改主流程。

   【回合状态机】
     idle       可以行动
     rolling    正在掷骰（骰子动画中）
     awaiting   已掷完，正在等 NPC 回复（大模型，慢）
     error      出错了，等玩家重试
   输入框与按钮的禁用状态完全由它决定，不会出现"点了两下发两次"。
   =========================================================================== */
(function (global) {
    'use strict';

    var CONFIG = global.MT.CONFIG;

    /* -----------------------------------------------------------------------
       玩家身份
       -----------------------------------------------------------------------
       player_id 是后端识别"这是谁"的唯一依据，它决定了：
         - 读哪个玩家的记忆（每个玩家 × 每个 NPC 一套独立记忆）
         - 读哪个玩家的好感度
       所以必须持久化：刷新页面后还得是同一个人，否则 NPC 就不认识你了。
       ----------------------------------------------------------------------- */
    function loadPlayerId() {
        var id = null;
        try { id = global.localStorage.getItem(CONFIG.STORAGE.playerId); } catch (e) { id = null; }
        if (!id) {
            // 生成一个短 id：mt_ + 6 位随机，够用且好念
            id = 'mt_' + Math.random().toString(36).slice(2, 8);
            try { global.localStorage.setItem(CONFIG.STORAGE.playerId, id); } catch (e) { /* 隐私模式忽略 */ }
        }
        return id;
    }

    function loadPlayerName() {
        var name = null;
        try { name = global.localStorage.getItem(CONFIG.STORAGE.playerName); } catch (e) { name = null; }
        return name || '无名旅人';
    }

    /* ----------------------------------------------------------------------- */
    var listeners = [];

    var state = {
        // ---- 身份 ----
        playerId: loadPlayerId(),
        playerName: loadPlayerName(),

        // ---- 后端能力 ----
        llmOk: true,
        llmError: '',
        mockMode: false,
        connected: false,

        // ---- 世界 ----
        scenes: [],            // GET /api/game/scenes 的结果
        sceneId: '',           // 当前所在场景
        actors: [],            // 当前场景里的 NPC（含 role）
        activeNpcId: '',       // 正在对话的 NPC
        npcIndex: {},          // npc_id -> {npc_id, name, title, ...}

        // ---- 玩法 ----
        affinity: {},          // npc_id -> {value, level, label, color, range, name, title}
        quests: [],
        clues: [],
        keyClueProgress: { have: 0, total: 0, ids: [] },
        ending: { available: false, text: '' },
        endingShown: false,

        // ---- 界面 ----
        log: [],               // 对话流水：[{kind:'player'|'npc'|'sys', text, ...}]
        phase: 'idle',         // idle / rolling / awaiting / error
        errorText: '',
        freshClues: {}         // clue_id -> true，用于给刚解锁的线索做高亮
    };

    /* -----------------------------------------------------------------------
       ★ 名字提取（让玩家名牌自动变成真名）
       -----------------------------------------------------------------------
       设计上有点"偷懒但很实用"：后端并没有"玩家昵称"这个字段 ——
       NPC 是通过对话自己把人名记进玩家画像的。前端要做的是**把名字捞回来**：
       玩家每次说话时我们监听输入文本，命中"我叫X / 我是X"就把名牌改成 X。
       这样不用加接口、不用改后端，名牌也会自动对上。
       ----------------------------------------------------------------------- */
    var NAME_PATTERNS = [
        /我(?:的名字)?叫[做]?\s*([一-龥A-Za-z]{1,8})/,
        /我是\s*([一-龥A-Za-z]{1,8})/,
        /叫我\s*([一-龥A-Za-z]{1,8})/
    ];

    function extractName(text) {
        if (!text) { return ''; }
        for (var i = 0; i < NAME_PATTERNS.length; i++) {
            var m = text.match(NAME_PATTERNS[i]);
            if (m && m[1]) { return m[1]; }
        }
        return '';
    }

    /* -----------------------------------------------------------------------
       状态读写
       ----------------------------------------------------------------------- */
    var State = {
        get: function () { return state; },

        subscribe: function (fn) {
            listeners.push(fn);
            return function () {
                var i = listeners.indexOf(fn);
                if (i >= 0) { listeners.splice(i, 1); }
            };
        },

        /** 批量打补丁并通知订阅者（patch 里同名的键覆盖旧值） */
        set: function (patch, silent) {
            if (patch) {
                for (var k in patch) {
                    if (Object.prototype.hasOwnProperty.call(patch, k)) {
                        state[k] = patch[k];
                    }
                }
            }
            if (!silent) { State.notify(); }
            return state;
        },

        notify: function () {
            for (var i = 0; i < listeners.length; i++) {
                try { listeners[i](state); } catch (e) {
                    // 一个订阅者出错不该拖垮其它订阅者，也不该让主流程挂掉
                    if (global.console) { global.console.error('[state] 订阅者出错', e); }
                }
            }
        },

        /* -------------------------------------------------------------------
           玩家
           ------------------------------------------------------------------- */
        setPlayerName: function (name) {
            name = String(name || '').trim().slice(0, 12) || '无名旅人';
            state.playerName = name;
            try { global.localStorage.setItem(CONFIG.STORAGE.playerName, name); } catch (e) { /* 忽略 */ }
            State.notify();
        },

        /** 从玩家说的话里尝试提取姓名 */
        maybeLearnName: function (text) {
            var name = extractName(text);
            if (name && name !== state.playerName) {
                State.setPlayerName(name);
                return name;
            }
            return '';
        },

        /* -------------------------------------------------------------------
           回合状态机
           ------------------------------------------------------------------- */
        setPhase: function (phase, errorText) {
            state.phase = phase;
            state.errorText = errorText || '';
            State.notify();
        },

        isBusy: function () {
            return state.phase === 'rolling' || state.phase === 'awaiting';
        },

        /* -------------------------------------------------------------------
           场景
           ------------------------------------------------------------------- */
        setScenes: function (list) {
            state.scenes = list || [];
            State.notify();
        },

        getScene: function (sceneId) {
            sceneId = sceneId || state.sceneId;
            for (var i = 0; i < state.scenes.length; i++) {
                if (state.scenes[i].scene_id === sceneId) { return state.scenes[i]; }
            }
            return null;
        },

        /** 切换场景：同时把对话对象设成该场景的"主人" */
        enterScene: function (sceneId, keepLog) {
            var scene = State.getScene(sceneId);
            if (!scene || scene.unlocked === false) { return false; }

            state.sceneId = sceneId;
            state.actors = scene.npcs || [];

            var resident = null;
            for (var i = 0; i < state.actors.length; i++) {
                if (state.actors[i].role === 'resident') { resident = state.actors[i]; break; }
            }
            state.activeNpcId = resident ? resident.npc_id : (state.actors[0] ? state.actors[0].npc_id : '');

            if (!keepLog) {
                // 场景切换在对话流里留一条分隔，玩家一眼能看出"换地方了"
                state.log.push({
                    kind: 'sys',
                    text: '—— 你来到了 ' + scene.name + ' ——'
                });
            }
            State.notify();
            return true;
        },

        setActiveNpc: function (npcId, silent) {
            state.activeNpcId = npcId || '';
            if (!silent) { State.notify(); }
        },

        activeActor: function () {
            for (var i = 0; i < state.actors.length; i++) {
                if (state.actors[i].npc_id === state.activeNpcId) { return state.actors[i]; }
            }
            return null;
        },

        /** 给 npc_id 找到名字与头衔（先从场景里找，再从全局索引找） */
        describeNpc: function (npcId) {
            for (var i = 0; i < state.actors.length; i++) {
                if (state.actors[i].npc_id === npcId) { return state.actors[i]; }
            }
            var a = state.affinity[npcId];
            if (a) { return { npc_id: npcId, name: a.name, title: a.title }; }
            return state.npcIndex[npcId] || { npc_id: npcId, name: npcId, title: '' };
        },

        /* -------------------------------------------------------------------
           对话流水
           ------------------------------------------------------------------- */
        pushLog: function (entry) {
            state.log.push(entry);
            // 只留最近 80 条：这是"本局界面上的对话记录"，
            // 真正长期的记忆在后端数据库里，不靠前端存
            if (state.log.length > 80) { state.log.splice(0, state.log.length - 80); }
            State.notify();
        },

        clearLog: function () {
            state.log = [];
            State.notify();
        },

        /* -------------------------------------------------------------------
           后端状态同步
           ------------------------------------------------------------------- */
        applyGameState: function (data) {
            if (!data) { return; }

            state.affinity = data.affinity || {};
            state.quests = data.quests || [];
            state.clues = data.clues || [];
            state.keyClueProgress = data.key_clue_progress || { have: 0, total: 0, ids: [] };

            var wasAvailable = state.ending && state.ending.available;
            state.ending = data.ending || { available: false, text: '' };

            // 标记本次新解锁的线索 —— 界面据此高亮
            var fresh = {};
            var newly = data.newly_unlocked_clues || [];
            for (var i = 0; i < newly.length; i++) {
                fresh[newly[i].clue_id] = true;
            }
            state.freshClues = fresh;

            State.notify();
            return {
                freshClues: newly,
                endingJustAvailable: !wasAvailable && state.ending.available
            };
        },

        /** 把 /api/npcs 的结果建成索引，方便随时查名字 */
        applyNpcList: function (data) {
            var list = (data && data.npcs) ? data.npcs : (Array.isArray(data) ? data : []);
            var idx = {};
            for (var i = 0; i < list.length; i++) {
                var n = list[i];
                if (n && n.npc_id) { idx[n.npc_id] = n; }
            }
            state.npcIndex = idx;
            State.notify();
        }
    };

    global.MT = global.MT || {};
    global.MT.State = State;
    global.MT.extractPlayerName = extractName;
})(window);
