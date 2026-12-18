// Community posts (site/love.json). The page ships one link per post; this script asks X for each
// post's own embed (author, picture, text, media, date) and shows that, read-only, in the link's place. A post X
// will not serve keeps its link. The community page is a feed, newest first, that takes in posts added
// while it is open; the home page's posts sit in a carousel. This file drives both.
(function () {
  "use strict";

  var root = document.documentElement;
  // The link-preview card (?card) shows none of this.
  if (root.classList.contains("og-mode")) return;
  var feed = document.querySelector("[data-love-feed]");
  function posts() {
    return Array.prototype.slice.call(document.querySelectorAll(".love-item[data-post]"));
  }
  if (!posts().length && !feed) return;

  function theme() {
    return root.getAttribute("data-theme") === "light" ? "light" : "dark";
  }

  /* ---------- live posts ---------- */
  var widgets = null; // a promise for X's embed library, loaded on first need

  function library() {
    if (!widgets) {
      widgets = new Promise(function (resolve, reject) {
        var script = document.createElement("script");
        script.src = "https://platform.twitter.com/widgets.js";
        script.async = true;
        script.onload = function () {
          if (window.twttr && window.twttr.ready) window.twttr.ready(resolve);
          else reject(new Error("no embed library"));
        };
        script.onerror = reject;
        document.head.appendChild(script);
      });
    }
    return widgets;
  }

  // Draw one post in the page's current theme. An embed keeps the theme it was made with, so a theme
  // change draws a new one and swaps it in once it is ready.
  function draw(item) {
    var wanted = theme();
    if (item.getAttribute("data-drawn") === wanted) return;
    item.setAttribute("data-drawn", wanted);
    var slot = document.createElement("div");
    // Held at no height, not hidden: X does not finish an embed in a box that is not laid out.
    slot.className = "love-live pending";
    item.appendChild(slot);
    library().then(function (twttr) {
      return twttr.widgets.createTweet(item.getAttribute("data-post"), slot, {
        theme: wanted,
        dnt: true,
        conversation: "none",
        cards: item.getAttribute("data-media") === "hidden" ? "hidden" : "visible",
        align: "center"
      });
    }).then(function (embed) {
      if (!embed || item.getAttribute("data-drawn") !== wanted) { slot.remove(); return; }
      Array.prototype.forEach.call(item.querySelectorAll(".love-live"), function (old) {
        if (old !== slot) old.remove();
      });
      // Read-only: the embed takes no clicks (see the styles); this link over it opens the post.
      var open = document.createElement("a");
      open.className = "love-open";
      open.href = item.querySelector(".love-card").href;
      open.rel = "noopener";
      open.setAttribute("aria-label", "Open " + item.querySelector(".love-card strong").textContent + "'s post on X");
      slot.appendChild(open);
      slot.classList.remove("pending");
      item.classList.add("is-live");
    }).catch(function () {
      slot.remove();
    });
  }

  // A post is fetched when it comes near the screen.
  var near = "IntersectionObserver" in window
    ? new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (!entry.isIntersecting) return;
          entry.target.setAttribute("data-seen", "");
          draw(entry.target);
        });
      }, { rootMargin: "600px" })
    : null;
  function adopt(item) {
    if (near) near.observe(item);
    else { item.setAttribute("data-seen", ""); draw(item); }
  }
  posts().forEach(adopt);
  new MutationObserver(function () {
    posts().forEach(function (item) { if (item.hasAttribute("data-seen")) draw(item); });
  }).observe(root, { attributes: true, attributeFilter: ["data-theme"] });

  /* ---------- the feed ---------- */
  // The community page re-reads the list of posts while it is open: a post added to the site appears
  // in its place, newest at the top, and one taken off the list leaves, with no reload.
  if (feed) {
    var source = feed.getAttribute("data-love-feed");
    var pill = document.querySelector("[data-love-new]");
    var address = /^https:\/\/x\.com\/([A-Za-z0-9_]{1,15})\/status\/([0-9]+)$/;
    var waiting = 0; // posts that arrived above the reader's place in the feed

    // A post's id grows with its time. Ids are too long for a number, so compare them as digits.
    var older = function (a, b) { return a.length !== b.length ? a.length < b.length : a < b; };

    // The same link the renderer writes (scripts/render_docs.py, _love_item).
    var make = function (post) {
      var item = document.createElement("div");
      item.className = "love-item is-new";
      item.setAttribute("data-post", post.id);
      var link = document.createElement("a");
      link.className = "love-card";
      link.href = post.url;
      link.rel = "noopener";
      var initial = document.createElement("span");
      initial.className = "love-initial";
      initial.setAttribute("aria-hidden", "true");
      initial.textContent = post.handle.charAt(0);
      var words = document.createElement("span");
      var name = document.createElement("strong");
      name.textContent = "@" + post.handle;
      var go = document.createElement("span");
      go.className = "go";
      go.textContent = "View on X \u2197";
      words.appendChild(name);
      words.appendChild(go);
      link.appendChild(initial);
      link.appendChild(words);
      item.appendChild(link);
      return item;
    };

    var announce = function () {
      if (!pill) return;
      pill.hidden = waiting === 0;
      pill.textContent = waiting === 1 ? "1 new post \u2191" : waiting + " new posts \u2191";
    };

    var merge = function (urls) {
      var listed = {};
      var arrivals = [];
      urls.forEach(function (url) {
        var parts = typeof url === "string" ? address.exec(url) : null;
        if (!parts) return;
        listed[parts[2]] = true;
        arrivals.push({ url: url, handle: parts[1], id: parts[2] });
      });
      if (!arrivals.length) return; // an empty or unreadable list changes nothing
      var have = {};
      Array.prototype.forEach.call(feed.querySelectorAll(".love-item[data-post]"), function (item) {
        var id = item.getAttribute("data-post");
        if (listed[id]) have[id] = true;
        else item.remove();
      });
      var anchored = window.CSS && CSS.supports && CSS.supports("overflow-anchor", "auto");
      arrivals.forEach(function (post) {
        if (have[post.id]) return;
        have[post.id] = true;
        var item = make(post);
        var next = null;
        var shown = feed.querySelectorAll(".love-item[data-post]");
        for (var i = 0; i < shown.length; i++) {
          if (older(shown[i].getAttribute("data-post"), post.id)) { next = shown[i]; break; }
        }
        feed.insertBefore(item, next);
        // A post that lands above the reader must not move what they are reading.
        var box = item.getBoundingClientRect();
        if (box.top < 0) {
          waiting += 1;
          if (!anchored) window.scrollBy(0, box.height + parseFloat(getComputedStyle(feed).rowGap || "0"));
        }
        adopt(item);
      });
      announce();
    };

    var refresh = function () {
      if (document.hidden || !window.fetch) return;
      fetch(source, { cache: "no-store" }).then(function (response) {
        return response.ok ? response.json() : null;
      }).then(function (data) {
        if (data && Array.isArray(data.posts)) merge(data.posts);
      }).catch(function () {});
    };

    if (pill) {
      pill.addEventListener("click", function () {
        waiting = 0;
        announce();
        var calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        window.scrollTo({ top: 0, behavior: calm ? "auto" : "smooth" });
      });
    }
    window.addEventListener("scroll", function () {
      if (waiting && feed.getBoundingClientRect().top >= 0) { waiting = 0; announce(); }
    }, { passive: true });
    setInterval(refresh, 60000);
    document.addEventListener("visibilitychange", refresh);
  }

  /* ---------- carousel ---------- */
  // Cards keep their place in the document and move by CSS order, so an embed is never reloaded.
  Array.prototype.forEach.call(document.querySelectorAll("[data-love-carousel]"), function (section) {
    var track = section.querySelector(".love-track");
    var prev = section.querySelector('[data-love="prev"]');
    var next = section.querySelector('[data-love="next"]');
    var toggle = section.querySelector('[data-love="autoplay"]');
    var count = section.querySelector('[data-love="count"]');
    var cards = Array.prototype.slice.call(track.children);
    var reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    var lead = 0;   // which card is leftmost
    var low = 0;    // that card's order
    var step = 1, visible = 1, last = 0;
    var looping = false, paused = false, hovered = false, inView = false;
    var frame = 0, before = 0, carry = 0, holdUntil = 0;
    var pad = function (n) { return (n < 10 ? "0" : "") + n; };

    cards.forEach(function (card, i) { card.style.order = i; });

    function index() {
      return Math.max(0, Math.min(last, Math.round(track.scrollLeft / step)));
    }

    function update() {
      var start = (lead + index()) % cards.length;
      var end = (start + visible - 1) % cards.length;
      var label = (visible === 1 ? pad(start + 1) : pad(start + 1) + "–" + pad(end + 1)) + " / " + pad(cards.length);
      if (count.textContent !== label) count.textContent = label;
      prev.disabled = !looping && index() === 0;
      next.disabled = !looping && index() === last;
    }

    // Send the card that has left one edge round to the other; the cards on screen stay where they are.
    function recycle(direction) {
      if (direction > 0) {
        cards[lead].style.order = low + cards.length;
        lead = (lead + 1) % cards.length;
        low += 1;
        track.scrollLeft -= step;
      } else {
        lead = (lead - 1 + cards.length) % cards.length;
        low -= 1;
        cards[lead].style.order = low;
        track.scrollLeft += step;
      }
    }

    function hold() {
      holdUntil = performance.now() + 1800;
    }

    function move(delta) {
      if (looping) {
        hold();
        if (delta < 0 && index() === 0) recycle(-1);
        if (delta > 0 && index() === last) recycle(1);
      }
      track.scrollTo({ left: (index() + delta) * step, behavior: reduced.matches ? "auto" : "smooth" });
    }

    function advance(time) {
      // Whole pixels only: the remainder carries over, so a fast display does not round the motion away.
      var elapsed = Math.min(time - before, 64);
      before = time;
      if (time >= holdUntil) {
        carry += elapsed * 0.05;
        if (carry >= 1) {
          var pixels = Math.floor(carry);
          carry -= pixels;
          if (track.scrollLeft + pixels >= track.scrollWidth - track.clientWidth) recycle(1);
          track.scrollLeft += pixels;
        }
      }
      frame = requestAnimationFrame(advance);
    }

    function sync() {
      cancelAnimationFrame(frame);
      looping = last > 0 && !reduced.matches;
      toggle.hidden = !looping;
      var reading = track.matches(":focus-visible") || !!track.querySelector(":focus-visible");
      // While it rolls, and while it is paused part-way, the track must not snap to a card.
      track.classList.toggle("rolling", looping && !reading);
      var running = looping && !paused && !hovered && inView && !document.hidden && !reading;
      count.setAttribute("aria-live", running ? "off" : "polite");
      update();
      if (running) {
        before = performance.now();
        carry = 0;
        frame = requestAnimationFrame(advance);
      }
    }

    function measure() {
      var first = cards[lead];
      var second = cards[(lead + 1) % cards.length];
      step = cards.length > 1 ? second.getBoundingClientRect().left - first.getBoundingClientRect().left : track.clientWidth;
      if (!(step > 0)) step = track.clientWidth || 1;
      visible = Math.max(1, Math.min(cards.length, Math.round(track.clientWidth / step)));
      last = cards.length - visible;
      prev.hidden = next.hidden = last === 0;
      sync();
    }

    prev.addEventListener("click", function () { move(-1); });
    next.addEventListener("click", function () { move(1); });
    toggle.addEventListener("click", function () {
      paused = !paused;
      toggle.classList.toggle("paused", paused);
      toggle.setAttribute("aria-label", paused ? "Resume automatic rotation" : "Pause automatic rotation");
      sync();
    });
    track.addEventListener("scroll", update, { passive: true });
    track.addEventListener("keydown", function (event) {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      var delta = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
      if (!delta) return;
      event.preventDefault();
      move(delta);
    });
    // A pointer over the posts stops them: a press inside an embed never reaches this page.
    track.addEventListener("pointerenter", function () { hovered = true; sync(); });
    track.addEventListener("pointerleave", function () { hovered = false; hold(); sync(); });
    track.addEventListener("wheel", hold, { passive: true });
    track.addEventListener("touchstart", hold, { passive: true });
    track.addEventListener("focusin", sync);
    track.addEventListener("focusout", sync);
    document.addEventListener("visibilitychange", sync);
    if (reduced.addEventListener) reduced.addEventListener("change", sync);
    if ("ResizeObserver" in window) new ResizeObserver(measure).observe(track);
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        inView = entries[0].isIntersecting;
        sync();
      }).observe(track);
    }
    measure();
  });
})();
