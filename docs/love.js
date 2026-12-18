// The home page's carousel of community posts (site/love.json, drawn by scripts/render_docs.py).
(function () {
  "use strict";

  // The link-preview card (?card) shows none of this.
  if (document.documentElement.classList.contains("og-mode")) return;

  // Cards keep their place in the document and move by CSS order, so focus stays on a card as it turns.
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
    // A pointer over the posts stops them.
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
