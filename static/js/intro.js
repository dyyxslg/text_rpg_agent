/* ===========================================================================
   intro.js —— 开局新手引导弹窗（第八个加载）
   ===========================================================================
   ★★ 这个文件是**纯新增**的，完全不碰 game.js / ui.js / dice.js / scenes.js：
       它只做三件事 —— 决定弹不弹、弹的时候等谁、点【开始冒险】时收起。
       状态、接口、渲染一概不参与，所以删掉这个文件 + index.html 里那一行
       <script> + 那段 HTML，游戏就回到改动前的样子。

   【什么时候弹】
     1. 玩家**第一次**进入游戏页面 → 自动弹。
        判定用 localStorage 的一个标记位，看过一次之后就不再打扰。
     2. 地址栏带 ?intro=1 → 强制弹（下面 STORE_KEY 旁边有说明）。
     3. localStorage 读不到（无痕模式、禁用了存储）→ 当作没看过，
        宁可多弹一次，也不能让第一次来的玩家漏掉序章。

   【为什么不能一进来就弹】
     首屏有一张 #boot「迷雾小镇」载入遮罩，z-index:200，盖在所有东西上面，
     而且它要等 /api/npcs、/api/game/state 都回来才淡出。
     如果这时候就把弹窗亮出来，那段 0.42s 的翻页动画会被遮罩吃掉 ——
     玩家真正看到弹窗时它已经静止了，像是"突然贴上来"的。
     所以这里用 MutationObserver 盯着 #boot 的 style，等它被
     game.js 的 finishBoot() 设成 display:none 之后，再亮弹窗。
     （没有监听 game.js 的任何事件 = 没有耦合；万一将来 boot 的收尾方式变了，
       下面那个 12 秒兜底也会把弹窗放出来，不会永远憋着。）
   =========================================================================== */
(function (global) {
    'use strict';

    /* 看过序章的标记位。想让它重新弹一次：在控制台执行
       localStorage.removeItem('mistside.intro.seen') 然后刷新；
       或者直接在地址栏后面加 ?intro=1。 */
    var STORE_KEY = 'mistside.intro.seen';

    var OVERLAY_ID = 'intro-overlay';
    var BTN_ID = 'btn-intro-start';

    function $(id) { return document.getElementById(id); }

    /** 有没有看过 */
    function alreadySeen() {
        try {
            return global.localStorage.getItem(STORE_KEY) === '1';
        } catch (e) {
            // 无痕模式 / 禁用存储会抛异常 —— 当作"没看过"
            return false;
        }
    }

    /** 记下"看过了"。写不进去也不报错：大不了下次再弹一遍 */
    function remember() {
        try { global.localStorage.setItem(STORE_KEY, '1'); } catch (e) { /* 忽略 */ }
    }

    /** ?intro=1 强制重看 —— 答辩演示时不用清缓存，加个参数就行 */
    function forced() {
        return /[?&]intro=1(&|$)/.test(global.location.search);
    }

    /** 收起弹窗，正式进入酒馆 */
    function close() {
        var overlay = $(OVERLAY_ID);
        if (!overlay) { return; }

        overlay.classList.remove('show');   // .overlay 的淡出（0.26s）
        remember();

        // 淡出动画走完再把焦点交给输入框：玩家一坐下就能直接打字，
        // 不用先拿鼠标点一下输入框。
        global.setTimeout(function () {
            var input = $('act-input');
            if (input && !input.disabled) { input.focus(); }
        }, 320);
    }

    function open() {
        var overlay = $(OVERLAY_ID);
        if (!overlay) { return; }
        overlay.classList.add('show');

        // 焦点落到【开始冒险】：键盘玩家按回车就能开始，
        // 读屏软件也能读到这是一个对话框。
        // ★ 必须等一小会儿（实测 60ms 足够）。因为 .overlay 是从
        //   visibility:hidden 过渡出来的，**在同一个 tick 里 focus() 会被
        //   浏览器当成"元素还不可见"直接忽略** —— 之前焦点就掉回了 <body>。
        var btn = $(BTN_ID);
        if (btn && btn.focus) {
            global.setTimeout(function () { btn.focus(); }, 60);
        }
    }

    /** 等首屏载入遮罩收起之后再执行 fn（原因见文件头） */
    function whenBootDone(fn) {
        var boot = $('boot');
        if (!boot || boot.style.display === 'none') { fn(); return; }

        var fired = false;
        function fire() {
            if (fired) { return; }
            fired = true;
            mo.disconnect();
            fn();
        }

        var mo = new MutationObserver(function () {
            if (boot.style.display === 'none') { fire(); }
        });
        mo.observe(boot, { attributes: true, attributeFilter: ['style'] });

        // 兜底：boot 若因为别的路径一直没被藏起来，别把弹窗永远扣着
        global.setTimeout(fire, 12000);
    }

    function init() {
        var btn = $(BTN_ID);
        if (btn) { btn.addEventListener('click', close); }

        if (!forced() && alreadySeen()) { return; }   // 老玩家：不打扰

        whenBootDone(open);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }

    global.MT = global.MT || {};
    global.MT.Intro = {
        open: open,
        close: close,
        storeKey: STORE_KEY
    };

})(this);
