/* ===========================================================================
   scenes.js —— 场景切换、立绘、氛围特效（第六个加载）
   ===========================================================================
   这个文件负责画面里最"好看"的两层：
     ① 背景场景层（.layer-scene）—— 换 data-scene，CSS 就换一张画
     ② NPC 角色层（.layer-actors）—— 按当前场景生成半身立绘
   外加装饰特效层里的氛围元素（烛火 / 浮尘 / 火星 / 雾带 / 符文）。

   【换场景为什么这么轻】
     背景的 7 个图层是写在 index.html 里的固定骨架，换场景只是改一个
     data-scene 属性，CSS 用属性选择器重新上色 —— 不重建 DOM、不换图片、
     不闪白。整套 6 张场景的"画"全在 CSS 里（见 scenes.css）。
   =========================================================================== */
(function (global) {
    'use strict';

    var CONFIG = global.MT.CONFIG;
    var State = global.MT.State;
    var UI = global.MT.UI;

    function $(id) { return document.getElementById(id); }

    /* ===========================================================================
       ① 背景场景层
       =========================================================================== */

    /** 换场景：改属性 + 播一次淡入 + 换图片槽位 */
    function applySceneArt(sceneId, animate) {
        var art = $('scene-art');
        if (art.getAttribute('data-scene') !== sceneId) {
            art.setAttribute('data-scene', sceneId);
            if (animate !== false) {
                art.classList.remove('fading');
                void art.offsetWidth;          // 强制回流，让动画能重播
                art.classList.add('fading');
            }
        }

        // ---- 图片槽位 ----
        // 约定：把背景图放到 static/assets/scenes/<scene_id>.png，
        // 页面刷新后就会自动盖在 CSS 画的场景之上。
        // 图片不存在时 onerror 会把这个 <img> 删掉，于是自动回退到 CSS 画面 ——
        // 所以"没有素材"这件事不会让页面出任何问题。
        var old = art.querySelector('.art-photo');
        if (old) { old.parentNode.removeChild(old); }

        var img = document.createElement('img');
        img.className = 'art-photo';
        img.alt = '';
        img.src = 'assets/scenes/' + sceneId + '.png';
        img.onerror = function () {
            if (img.parentNode) { img.parentNode.removeChild(img); }
        };
        art.appendChild(img);
    }

    /* ===========================================================================
       ② NPC 角色层
       ===========================================================================
       每个角色是一组空 div，靠 CSS 拼出人形（配色与配件按 data-npc 区分）。
       立绘站在场景里、底部被对话面板压住 —— 这是"半身立绘"而不是"贴头像"。
       =========================================================================== */
    function buildActor(actor, isActive) {
        var wrap = document.createElement('div');
        wrap.className = 'actor' + (actor.role === 'roamer' ? ' actor--roamer' : '');
        wrap.setAttribute('data-npc', actor.npc_id);
        wrap.setAttribute('data-role', actor.role || 'resident');
        wrap.setAttribute('data-npc-id', actor.npc_id);      // 供点击事件读取
        wrap.title = actor.name + '（' + (actor.title || '') + '）';

        // 环境光晕：把立绘与场景色调"焊"在一起（颜色在 actors.css 里按 data-npc 定）
        wrap.appendChild(UI.el('div', 'actor-aura'));
        // 落地投影：让人物真的踩在地上
        wrap.appendChild(UI.el('div', 'actor-shadow'));

        // 人形本体
        // 顺序即叠放顺序：披风在最里 → 双臂 → 躯干 → 脖子 → 头 → 头发 → 面部 → 道具
        var fig = UI.el('div', 'actor-figure');
        fig.appendChild(UI.el('div', 'fig-cloak'));
        fig.appendChild(UI.el('div', 'fig-arm fig-arm--l'));
        fig.appendChild(UI.el('div', 'fig-arm fig-arm--r'));
        fig.appendChild(UI.el('div', 'fig-torso'));
        fig.appendChild(UI.el('div', 'fig-neck'));
        fig.appendChild(UI.el('div', 'fig-head'));
        fig.appendChild(UI.el('div', 'fig-hair'));
        fig.appendChild(UI.el('div', 'fig-face'));
        fig.appendChild(UI.el('div', 'fig-prop'));
        wrap.appendChild(fig);

        // 图片槽位：static/assets/portraits/<npc_id>.png
        // 加载成功就给人形盖上照片（加 has-photo 类把 CSS 人形藏起来）
        var img = document.createElement('img');
        img.className = 'actor-img';
        img.alt = '';
        img.src = 'assets/portraits/' + actor.npc_id + '.png';
        img.onload = function () { wrap.classList.add('has-photo'); };
        img.onerror = function () {
            if (img.parentNode) { img.parentNode.removeChild(img); }
        };
        wrap.appendChild(img);

        // 名牌
        var label = UI.el('div', 'actor-label');
        label.appendChild(UI.el('span', 'actor-name', actor.name));
        label.appendChild(UI.el('span', 'actor-title', actor.title || ''));
        wrap.appendChild(label);

        return wrap;
    }

    function renderActors() {
        var s = State.get();
        var layer = $('layer-actors');
        UI.clear(layer);

        if (!s.actors.length) {
            layer.appendChild(UI.el('div', 'actors-empty', '此处空无一人'));
            return;
        }

        for (var i = 0; i < s.actors.length; i++) {
            var a = s.actors[i];
            var node = buildActor(a, a.npc_id === s.activeNpcId);
            if (a.npc_id === s.activeNpcId) {
                node.classList.add('actor--active');
            }
            layer.appendChild(node);
        }
    }

    /** 只更新"谁在说话"的高亮，不重建 DOM（重建会让入场动画重播一次） */
    function updateActorHighlight() {
        var s = State.get();
        var nodes = document.querySelectorAll('#layer-actors .actor');
        for (var i = 0; i < nodes.length; i++) {
            var id = nodes[i].getAttribute('data-npc-id');
            nodes[i].classList.toggle('actor--active', id === s.activeNpcId);
        }
    }

    /* ===========================================================================
       ④ 装饰特效层
       ===========================================================================
       配方来自 config.js 的 AMBIENT，用哪个由场景数据里的 ambient 数组决定
       （例如酒馆是 ["candle","dust","fog"]，铁匠铺是 ["spark","ember","fog"]）。
       =========================================================================== */
    function rand(min, max) { return min + Math.random() * (max - min); }

    function renderAmbient(scene) {
        var layer = $('amb-fx');
        UI.clear(layer);
        if (!scene) { return; }

        var kinds = scene.ambient || [];
        for (var k = 0; k < kinds.length; k++) {
            var recipe = CONFIG.AMBIENT[kinds[k]];
            if (!recipe) { continue; }
            spawnAmbient(layer, recipe);
        }
    }

    function spawnAmbient(layer, recipe) {
        for (var i = 0; i < recipe.count; i++) {
            var node = document.createElement('div');
            node.className = recipe.cls;

            var spot = recipe.spots ? recipe.spots[i % recipe.spots.length] : null;
            var jitter = recipe.jitter || 0;

            if (spot) {
                node.style.left = (spot.x + rand(-jitter, jitter)) + '%';
                node.style.top = (spot.y + rand(-jitter, jitter)) + '%';
                if (spot.size) {
                    node.style.width = spot.size + 'rem';
                    node.style.height = spot.size + 'rem';
                }
                if (spot.w) { node.style.width = spot.w + '%'; }
                if (spot.h) { node.style.height = spot.h + 'rem'; }

            } else if (recipe.spread) {
                // 铺满整屏、随机高度起步，靠 animation-delay 错开，看起来是连续飘的
                node.style.left = rand(0, 100) + '%';
                node.style.top = rand(30, 100) + '%';
                node.style.width = recipe.size + 'rem';
                node.style.height = recipe.size + 'rem';
                node.style.background = recipe.color;
                node.style.boxShadow = '0 0 0.5rem ' + recipe.color;
            }

            if (recipe.duration) {
                node.style.animationDuration = rand(recipe.duration[0], recipe.duration[1]) + 's';
                // 负延迟 = 一上来就有元素飘在半空中，不用等第一批飘上去
                node.style.animationDelay = '-' + rand(0, recipe.duration[1]) + 's';
                node.style.setProperty('--dx', rand(-2.5, 2.5).toFixed(2) + 'rem');
            } else if (spot) {
                node.style.animationDelay = '-' + rand(0, 5).toFixed(2) + 's';
            }

            layer.appendChild(node);
        }
    }

    /* ===========================================================================
       对外
       =========================================================================== */
    function renderSceneLayers(animate) {
        var s = State.get();
        var scene = State.getScene();
        applySceneArt(s.sceneId, animate);
        renderActors();
        renderAmbient(scene);
    }

    global.MT = global.MT || {};
    global.MT.Scenes = {
        applySceneArt: applySceneArt,
        renderActors: renderActors,
        updateActorHighlight: updateActorHighlight,
        renderAmbient: renderAmbient,
        renderSceneLayers: renderSceneLayers
    };
})(window);
