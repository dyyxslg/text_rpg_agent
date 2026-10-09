/* ===========================================================================
   dice.js —— 骰子动画与判定流程（第五个加载）
   ===========================================================================
   【流程与分工】
     game.js            负责发请求（POST /api/game/roll）
     dice.js（本文件）   负责把**已经拿到的真实结果**演成一段 1.9 秒的动画

   ★ 为什么是"先拿结果再演"？
     因为 /api/game/roll 是纯规则、毫秒级返回；而 /api/chat 要等大模型好几秒。
     如果把判定和大模型放在一个请求里，玩家得先干等几秒、骰子才落下来，
     动画的时机就完全错了。
     现在的做法：先掷骰拿到真实点数（快）→ 播动画 → 再去要大模型的叙述（慢）。
     玩家看到的是"骰子转完 → NPC 开口"，节奏正好。

   【节奏表】见 config.js 的 TIMING，整段约 1.9 秒：
     0.00s 骰子从上方砸下来并翻滚，0.95s 时整屏震一下
     1.05s 骰子定住、弹一下，点数锁定为真实值
     1.27s 判定等级横幅砸下来
     1.57s 好感度变化飘出
     之后停留一段时间自动收起（也可以点一下提前跳过）
   =========================================================================== */
(function (global) {
    'use strict';

    var CONFIG = global.MT.CONFIG;
    var TIMING = CONFIG.TIMING;
    var UI = global.MT.UI;

    function $(id) { return document.getElementById(id); }

    var overlay = null;
    var box = null;
    var numEl = null;
    var timers = [];
    var flickerTimer = null;
    var skipRequested = false;
    var animating = false;

    function later(fn, ms) {
        var t = global.setTimeout(fn, ms);
        timers.push(t);
        return t;
    }

    function clearTimers() {
        for (var i = 0; i < timers.length; i++) { global.clearTimeout(timers[i]); }
        timers = [];
        if (flickerTimer) {
            global.clearInterval(flickerTimer);
            flickerTimer = null;
        }
    }

    /* -----------------------------------------------------------------------
       初始化：把元素抓一次存起来
       ----------------------------------------------------------------------- */
    function init() {
        overlay = $('dice-overlay');
        box = $('dice-box');
        numEl = $('die-num');

        // 点击任意处可以提前结束动画（等不及的玩家不用干等）
        overlay.addEventListener('click', function () {
            if (!animating) { return; }
            if (box.classList.contains('settled')) {
                // 已经落定了，就立刻收起
                skipRequested = true;
                finishEarly();
            }
        });
    }

    var finishResolver = null;

    function finishEarly() {
        clearTimers();
        hide();
        if (finishResolver) {
            var r = finishResolver;
            finishResolver = null;
            r();
        }
    }

    function hide() {
        animating = false;
        overlay.classList.remove('show');
        box.classList.remove('rolling', 'settled', 'landed', 'nat20', 'nat1');
        box.removeAttribute('data-outcome');
        ['dice-verdict', 'dice-math', 'dice-aff', 'dice-levelup'].forEach(function (id) {
            var n = $(id);
            n.classList.remove('show');
            n.textContent = '';
        });
        $('dice-skip').classList.remove('show');
        $('stage').classList.remove('shake');
    }

    /* -----------------------------------------------------------------------
       翻滚时的点数闪动
       -----------------------------------------------------------------------
       数字每 55ms 换一次，全是随机的 1-20。
       玩家看到的是"它一直在转"，落定那一刻才会知道真的是几点 ——
       这一点是判定类玩法的全部乐趣所在，不能省。
       ----------------------------------------------------------------------- */
    function startFlicker() {
        flickerTimer = global.setInterval(function () {
            if (skipRequested) { return; }
            numEl.textContent = String(1 + Math.floor(Math.random() * 20));
        }, TIMING.numberFlickerHz);
    }

    function stopFlicker(finalValue) {
        if (flickerTimer) {
            global.clearInterval(flickerTimer);
            flickerTimer = null;
        }
        numEl.textContent = String(finalValue);
    }

    /* -----------------------------------------------------------------------
       判定等级横幅
       ----------------------------------------------------------------------- */
    function paintVerdict(r) {
        var v = $('dice-verdict');
        v.className = 'dice-verdict ' + r.outcome;
        v.textContent = r.outcome_label;
        // 重新触发动画：先摘掉类、强制回流、再加回去
        void v.offsetWidth;
        v.classList.add('show');
    }

    function paintMath(r) {
        var m = $('dice-math');
        UI.clear(m);

        m.appendChild(document.createTextNode('D20 '));
        m.appendChild(UI.el('span', 'mm', r.roll));

        // 好感度修正：正数显示 +N，负数显示 -N，0 也显示出来（让玩家知道"这次没加成"）
        var modText = (r.modifier >= 0 ? ' + ' : ' − ') + Math.abs(r.modifier);
        m.appendChild(UI.el('span', r.modifier >= 0 ? 'plus' : 'minus', modText));
        m.appendChild(document.createTextNode(' = '));
        m.appendChild(UI.el('span', 'mm', r.total));
        m.appendChild(document.createTextNode('　对抗　难度 ' + r.dc));
        m.appendChild(document.createTextNode('　·　' + r.skill));

        if (r.is_natural_20) {
            m.appendChild(document.createTextNode('　·　天然 20'));
        } else if (r.is_natural_1) {
            m.appendChild(document.createTextNode('　·　天然 1'));
        }

        m.classList.add('show');
    }

    function paintAffinity(r) {
        var a = $('dice-aff');
        UI.clear(a);

        var who = r.npc_name || '';
        var delta = r.affinity_delta;
        var kind = delta > 0 ? 'up' : (delta < 0 ? 'down' : 'same');
        var sign = delta > 0 ? '+' : (delta < 0 ? '−' : '±');

        a.appendChild(document.createTextNode(who + ' 好感度 '));
        a.appendChild(UI.el('span', null, sign + Math.abs(delta)));
        a.appendChild(document.createTextNode('　' + r.affinity_before + ' → ' + r.affinity_after
            + '（' + r.affinity_label + '）'));
        a.className = 'dice-aff ' + kind;
        void a.offsetWidth;
        a.classList.add('show');

        // 跨档时额外提示一句：这是"关系真的变了"的标志
        if (r.affinity_level_changed) {
            var l = $('dice-levelup');
            l.textContent = '关系发生变化：' + r.affinity_description.split('——')[0];
            l.classList.add('show');
        }
    }

    /* ===========================================================================
       对外主函数：播一段判定动画，动画放完 / 被跳过时 resolve
       ===========================================================================
       @param {object} r  POST /api/game/roll 的返回体
       @returns {Promise}
       =========================================================================== */
    function play(r) {
        initOnce();
        clearTimers();
        skipRequested = false;
        animating = true;

        // 清理上一轮残留
        box.classList.remove('settled', 'landed', 'nat20', 'nat1');
        box.removeAttribute('data-outcome');
        $('dice-verdict').className = 'dice-verdict';
        $('dice-verdict').textContent = '';
        $('dice-math').className = 'dice-math';
        $('dice-math').textContent = '';
        $('dice-aff').className = 'dice-aff';
        $('dice-aff').textContent = '';
        $('dice-levelup').className = 'dice-levelup';
        $('dice-levelup').textContent = '';
        $('dice-skip').classList.remove('show');

        // 标题：这次判的是什么
        $('dice-caption').textContent = r.action_label + ' 判 定';

        var actionLabel = r.action_label;

        // ---- 第 0 拍：拉起遮罩、骰子开始翻滚 ----
        overlay.classList.add('show');
        numEl.textContent = '20';
        void box.offsetWidth;                 // 强制回流，保证动画从头播
        box.classList.add('rolling');
        startFlicker();

        // ---- 第 1 拍：砸地，整屏震一下 ----
        later(function () {
            if (skipRequested) { return; }
            $('stage').classList.add('shake');
            later(function () { $('stage').classList.remove('shake'); }, 460);
        }, TIMING.shakeAt);

        return new Promise(function (resolve) {
            finishResolver = resolve;

            // ---- 第 2 拍：落定，点数锁定为真实值 ----
            later(function () {
                if (skipRequested) { return; }
                stopFlicker(r.roll);
                box.classList.remove('rolling');
                box.classList.add('settled');
                box.setAttribute('data-outcome', r.outcome);

                // 重新触发一次落定动画
                void box.offsetWidth;
                box.classList.add('landed');

                if (r.is_natural_20) { box.classList.add('nat20'); }
                if (r.is_natural_1) { box.classList.add('nat1'); }

                // ---- 第 3 拍：判定等级横幅 ----
                later(function () {
                    if (skipRequested) { return; }
                    paintVerdict(r);

                    // ---- 第 4 拍：算式 + 好感度 ----
                    later(function () {
                        if (skipRequested) { return; }
                        paintMath(r);
                        later(function () {
                            if (skipRequested) { return; }
                            paintAffinity(r);
                            // 提示"可以点一下继续"
                            later(function () {
                                if (!skipRequested) { $('dice-skip').classList.add('show'); }
                            }, 500);
                            // 停留后自动收起
                            later(function () {
                                if (skipRequested) { return; }
                                finishEarly();
                            }, TIMING.holdAfter);
                        }, TIMING.affinityDelay);
                    }, TIMING.verdictDelay);
                }, TIMING.verdictDelay);
            }, TIMING.diceTumble);
        });
    }

    var inited = false;
    function initOnce() {
        if (!inited) {
            init();
            inited = true;
        }
    }

    global.MT = global.MT || {};
    global.MT.Dice = {
        play: play,
        init: function () { initOnce(); }
    };
})(window);
