/* ===========================================================================
   ui.js —— 把状态画成 DOM（第四个加载）
   ===========================================================================
   【一条规矩】这个文件里**只读状态、只写 DOM**，不发请求、不改状态。
   所有"点击之后要干什么"都交给 game.js —— 这样界面逻辑和数据逻辑不会缠在一起，
   答辩时也能一句话说清："ui.js 负责显示，game.js 负责流程"。

   【安全】全部用 textContent 赋值，不用 innerHTML 拼字符串。
   因为对话框里会出现 NPC 生成的大模型文本，直接拼 HTML 等于把 XSS 的口子开着。
   =========================================================================== */
(function (global) {
    'use strict';

    var State = global.MT.State;
    var CONFIG = global.MT.CONFIG;

    function $(id) { return document.getElementById(id); }

    function el(tag, cls, text) {
        var node = document.createElement(tag);
        if (cls) { node.className = cls; }
        if (text !== undefined && text !== null) { node.textContent = String(text); }
        return node;
    }

    function clear(node) {
        while (node && node.firstChild) { node.removeChild(node.firstChild); }
        return node;
    }

    /* ===========================================================================
       场景标题
       =========================================================================== */
    function renderScene() {
        var s = State.get();
        var scene = State.getScene();
        if (!scene) { return; }
        $('scene-name').textContent = scene.name;
        $('scene-sub').textContent = scene.subtitle || '';
        $('scene-desc').textContent = scene.description || '';
        // 玩家名牌上的"在哪"
        $('player-loc').textContent = '迷雾小镇 · ' + scene.name;
        // 让 CSS 知道现在是什么场景（背景层据此换装）
        $('scene-art').setAttribute('data-scene', scene.scene_id);
    }

    /* ===========================================================================
       好感度面板
       ===========================================================================
       颜色分档必须与后端一致：0-30 红（冷淡）/ 31-60 黄（中立）/ 61-100 古铜金（友好）
       后端直接把档位名放在 affinity_color 里了，前端只管套 CSS 类。
       =========================================================================== */
    function renderAffinity() {
        var s = State.get();
        var box = clear($('aff-list'));

        // 按场景里的人物顺序显示（主角在前、路过的在后），
        // 这样左侧的条目顺序和画面里立绘的顺序是对得上的
        var order = [], seen = {};
        var i;
        for (i = 0; i < s.actors.length; i++) {
            var id = s.actors[i].npc_id;
            if (!seen[id]) { seen[id] = 1; order.push(id); }
        }
        for (var k in s.affinity) {
            if (!seen[k]) { seen[k] = 1; order.push(k); }
        }

        for (i = 0; i < order.length; i++) {
            var npcId = order[i];
            var a = s.affinity[npcId];
            if (!a) { continue; }

            var row = el('div', 'aff-row' + (npcId === s.activeNpcId ? ' active' : ''));
            row.setAttribute('data-npc', npcId);
            row.title = a.title + '｜' + a.value + ' / 100';

            var head = el('div', 'aff-head');
            head.appendChild(el('span', 'aff-name', a.name));
            var right = el('span', 'aff-value');
            right.appendChild(el('span', 'aff-label ' + a.color, a.label));
            right.appendChild(document.createTextNode('  ' + a.value));
            head.appendChild(right);
            row.appendChild(head);

            var track = el('div', 'aff-track');
            var fill = el('div', 'aff-fill ' + a.color);
            fill.style.width = Math.max(0, Math.min(100, a.value)) + '%';
            track.appendChild(fill);
            row.appendChild(track);

            box.appendChild(row);
        }
    }

    /* ===========================================================================
       任务面板
       =========================================================================== */
    function renderQuests() {
        var s = State.get();
        var box = clear($('quest-body'));

        if (!s.quests.length) {
            box.appendChild(el('div', 'dlg-empty', '还没有接到任何事。'));
            return;
        }

        for (var i = 0; i < s.quests.length; i++) {
            var q = s.quests[i];
            var wrap = el('div', 'quest-item quest-item--' + (q.type === 'main' ? 'main' : 'side'));

            var titleRow = el('div', 'quest-title');
            titleRow.appendChild(el('span', null, (q.type === 'main' ? '◆ ' : '◇ ') + q.title));
            titleRow.appendChild(el('span', 'quest-progress', q.done_count + '/' + q.total_count));
            wrap.appendChild(titleRow);

            var ul = el('ul', 'quest-objectives');
            for (var j = 0; j < q.objectives.length; j++) {
                var o = q.objectives[j];
                var li = el('li', o.done ? 'done' : '', o.text);
                ul.appendChild(li);
            }
            wrap.appendChild(ul);
            box.appendChild(wrap);
        }
    }

    /* ===========================================================================
       线索面板
       =========================================================================== */
    function renderClues() {
        var s = State.get();
        $('clue-key-count').textContent = s.keyClueProgress.have + ' / ' + s.keyClueProgress.total;

        var box = clear($('clue-list'));
        // 关键线索的完整名单由后端下发（key_clue_progress.all_ids），
        // 前端不自己写死 id —— 那样一改配置就前后端对不上。
        var keyIds = s.keyClueProgress.all_ids || [];

        for (var i = 0; i < s.clues.length; i++) {
            var c = s.clues[i];
            var isKey = keyIds.indexOf(c.clue_id) >= 0;

            var cls = 'clue-item';
            if (!c.unlocked) { cls += ' locked'; }
            if (c.unlocked && isKey) { cls += ' key'; }
            if (s.freshClues[c.clue_id]) { cls += ' fresh'; }

            var item = el('div', cls);
            var body = el('div');
            body.appendChild(el('div', null, c.unlocked ? c.title : '？ ？ ？'));
            if (c.unlocked && c.text) {
                body.appendChild(el('div', 'clue-text', c.text));
            }
            item.appendChild(body);

            // 鼠标停上去能看到来源
            if (c.unlocked && c.source_npc) {
                var src = State.describeNpc(c.source_npc);
                item.title = '来源：' + (src.name || c.source_npc);
            }
            box.appendChild(item);
        }
    }

    /* ===========================================================================
       对话面板
       =========================================================================== */
    function renderDialogue() {
        var s = State.get();
        var box = $('dlg-body');
        var atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;

        clear(box);
        if (!s.log.length) {
            var hint = el('div', 'dlg-empty');
            hint.textContent = s.sceneId
                ? '点击立绘或左侧好感度一栏，选定要对话的人；再在下方输入你的行动。'
                : '正在载入…';
            box.appendChild(hint);
        }

        for (var i = 0; i < s.log.length; i++) {
            var e = s.log[i];
            if (e.kind === 'player') {
                var p = el('div', 'dlg-line player');
                p.appendChild(el('span', 'who', s.playerName + '：'));
                p.appendChild(document.createTextNode(e.text));
                box.appendChild(p);

            } else if (e.kind === 'npc') {
                var n = el('div', 'dlg-line npc');
                n.appendChild(el('span', 'who', (e.name || '？')));
                n.appendChild(document.createTextNode(e.text));
                box.appendChild(n);

            } else {
                // 系统提示：判定结果 / 场景切换 / 线索解锁
                var sys = el('div', 'dlg-line sys');
                if (e.outcome) {
                    sys.appendChild(document.createTextNode('【' + e.text + '：'));
                    sys.appendChild(el('span', 'outcome ' + e.outcome, e.outcomeLabel || ''));
                    sys.appendChild(document.createTextNode('】'));
                } else {
                    sys.appendChild(document.createTextNode('【' + e.text + '】'));
                }
                box.appendChild(sys);
            }
        }

        // 只有玩家本来就在底部时才自动跟随 —— 否则玩家往上翻记录会被强行拽下来
        if (atBottom || s.log.length <= 2) {
            box.scrollTop = box.scrollHeight;
        }
    }

    /* ===========================================================================
       对话框头部：说话人
       =========================================================================== */
    function renderSpeaker() {
        var s = State.get();
        var actor = State.activeActor();
        var nameEl = $('dlg-speaker');
        var titleEl = $('dlg-speaker-title');

        clear(nameEl);
        if (actor) {
            nameEl.appendChild(document.createTextNode(actor.name));
            titleEl.textContent = actor.title || '';
        } else {
            nameEl.appendChild(document.createTextNode('旁白'));
            titleEl.textContent = '';
        }
        nameEl.appendChild(titleEl);

        // 右侧的状态字：忙碌时显示"…"，空闲时显示当前回合数
        var status = $('dlg-status');
        if (s.phase === 'rolling') {
            status.className = 'dlg-status dots';
            status.textContent = '判定中';
        } else if (s.phase === 'awaiting') {
            status.className = 'dlg-status dots';
            status.textContent = '对方正在回应';
        } else if (s.phase === 'error') {
            status.className = 'dlg-status';
            status.textContent = '出错了';
        } else {
            status.className = 'dlg-status';
            status.textContent = '';
        }
    }

    /* ===========================================================================
       玩家名牌
       =========================================================================== */
    function renderPlayer() {
        var s = State.get();
        var node = $('player-name');
        // 改名时这个位置会被一个 <input> 临时占住，此时 $('player-name') 是 null。
        // 重绘不该因此报错 —— 直接跳过，等改名结束元素回来再画。
        if (!node) { return; }
        node.textContent = s.playerName;
        node.title = '点击可以改名字';
    }

    /* ===========================================================================
       底部操作区的可用状态
       ===========================================================================
       忙碌时禁用输入与所有按钮 —— 这就是回合制该有的手感：
       你做出了选择，就得等结果。
       =========================================================================== */
    function renderControls() {
        var s = State.get();
        var busy = State.isBusy();
        var hasNpc = !!s.activeNpcId;

        var input = $('act-input');
        input.disabled = busy;
        $('btn-send').disabled = busy || !hasNpc;
        $('btn-send').textContent = busy ? '…' : '行动';

        var btns = document.querySelectorAll('#act-quick .btn');
        for (var i = 0; i < btns.length; i++) {
            var isLeave = btns[i].getAttribute('data-action') === 'leave';
            // "离开"不需要选定对象，其它四个行动都要有对话对象
            btns[i].disabled = busy || (!isLeave && !hasNpc);
        }

        input.placeholder = hasNpc
            ? '你要做什么？（例如：我试着说服他放我出北门）'
            : '先选一个可以说话的人';
    }

    /* ===========================================================================
       小镇地图覆盖层
       =========================================================================== */
    function renderMap() {
        var s = State.get();
        var grid = clear($('map-grid'));

        for (var i = 0; i < s.scenes.length; i++) {
            var sc = s.scenes[i];
            var locked = sc.unlocked === false;
            var card = el('div', 'map-card'
                + (locked ? ' locked' : '')
                + (sc.scene_id === s.sceneId ? ' current' : ''));
            card.setAttribute('data-scene', sc.scene_id);

            var nameRow = el('div', 'map-name');
            nameRow.appendChild(el('span', null, sc.name));
            if (sc.scene_id === s.sceneId) {
                nameRow.appendChild(el('span', 'map-here', '当前'));
            }
            card.appendChild(nameRow);
            card.appendChild(el('div', 'map-sub', sc.subtitle || ''));

            var names = [];
            for (var j = 0; j < (sc.npcs || []).length; j++) {
                var n = sc.npcs[j];
                names.push(n.name + (n.role === 'roamer' ? '（路过）' : ''));
            }
            card.appendChild(el('div', 'map-npcs', names.length ? '在场：' + names.join('、') : '此处无人'));

            if (locked && sc.unlock_hint) {
                card.appendChild(el('div', 'map-hint', sc.unlock_hint));
            }
            grid.appendChild(card);
        }
    }

    /* ===========================================================================
       提示条
       =========================================================================== */
    function toast(text, kind, ms) {
        var stack = $('toast-stack');
        var t = el('div', 'toast' + (kind ? ' toast--' + kind : ''), text);
        stack.appendChild(t);
        global.setTimeout(function () {
            if (t.parentNode) { t.parentNode.removeChild(t); }
        }, ms || 2600);
    }

    /** 飘字：好感度 +5 之类，从某个元素旁边飘上去 */
    function floatNumber(anchor, text, kind) {
        if (!anchor) { return; }
        var rect = anchor.getBoundingClientRect();
        var stageRect = $('stage').getBoundingClientRect();
        var span = el('div', 'float-num', text);
        span.style.left = (rect.left - stageRect.left + rect.width * 0.7) + 'px';
        span.style.top = (rect.top - stageRect.top - 4) + 'px';
        span.style.color = kind === 'up' ? '#b6e88a' : (kind === 'down' ? '#e08a76' : '#e8dcc0');
        $('stage').appendChild(span);
        global.setTimeout(function () {
            if (span.parentNode) { span.parentNode.removeChild(span); }
        }, 1400);
    }

    /* ===========================================================================
       连接异常提示条
       =========================================================================== */
    function setConnBanner(text) {
        var banner = $('conn-banner');
        if (text) {
            $('conn-text').textContent = text;
            banner.classList.add('show');
        } else {
            banner.classList.remove('show');
        }
    }

    /* ===========================================================================
       结局
       =========================================================================== */
    function showEnding(text) {
        $('ending-text').textContent = text || '';
        $('ending-banner').classList.add('show');
    }

    function hideEnding() {
        $('ending-banner').classList.remove('show');
    }

    /* ===========================================================================
       总重绘
       =========================================================================== */
    function renderAll() {
        renderScene();
        renderAffinity();
        renderQuests();
        renderClues();
        renderSpeaker();
        renderDialogue();
        renderPlayer();
        renderControls();
    }

    global.MT = global.MT || {};
    global.MT.UI = {
        $: $,
        el: el,
        clear: clear,
        renderAll: renderAll,
        renderScene: renderScene,
        renderAffinity: renderAffinity,
        renderQuests: renderQuests,
        renderClues: renderClues,
        renderDialogue: renderDialogue,
        renderSpeaker: renderSpeaker,
        renderControls: renderControls,
        renderMap: renderMap,
        toast: toast,
        floatNumber: floatNumber,
        setConnBanner: setConnBanner,
        showEnding: showEnding,
        hideEnding: hideEnding
    };
})(window);
