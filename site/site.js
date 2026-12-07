/* The theme toggle, like the sun button in the app's corner: dark or light,
   remembered for next time, otherwise the system's choice. */
(function () {
  "use strict";

  var root = document.documentElement;
  var button = document.querySelector("button.theme");
  var system = window.matchMedia("(prefers-color-scheme: light)");

  function current() {
    var picked = root.getAttribute("data-theme");
    if (picked) { return picked; }
    return system.matches ? "light" : "dark";
  }

  function show() {
    var theme = current();
    if (button) {
      var other = theme === "dark" ? "light" : "dark";
      var label = button.getAttribute("data-label-" + other)
        || ("Switch to the " + other + " theme");
      button.setAttribute("aria-label", label);
    }
    // the browser bar follows the theme shown, picked or the system's: the
    // page background, read from the palette
    var bar = getComputedStyle(root).getPropertyValue("--mantle").trim();
    if (bar) {
      document.querySelectorAll('meta[name="theme-color"]').forEach(
        function (meta) { meta.setAttribute("content", bar); });
    }
    document.dispatchEvent(new CustomEvent("stemma-theme"));
  }

  if (button) {
    button.addEventListener("click", function () {
      var next = current() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("stemma-theme", next); } catch (e) {}
      show();
    });
  }
  if (system.addEventListener) { system.addEventListener("change", show); }
  show();
})();

/* The feature drawings animate only while their card is on screen. */
(function () {
  "use strict";

  var cards = document.querySelectorAll("ul.features li");
  if (!("IntersectionObserver" in window)) {
    cards.forEach(function (card) { card.classList.add("live"); });
    return;
  }
  var seen = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      entry.target.classList.toggle("live", entry.isIntersecting);
    });
  });
  cards.forEach(function (card) { seen.observe(card); });
})();

/* Clicking the arpeggio logo replays the app's Am7 jingle and letter glow.
   As in the app, the sound starts first and the letters follow it by
   LAG_MS (LOGO_AUDIO_VISUAL_LAG_MS), so they land on the notes. */
(function () {
  "use strict";

  var LAG_MS = 48;
  var mark = document.querySelector("button.mark");
  if (!mark) { return; }
  var src = mark.getAttribute("data-tune");
  var audio = null;
  var timer = null;
  var start = null;

  // fetched once the visitor heads for the logo, so a first click
  // does not wait on the download
  function load() {
    if (!audio && src) {
      try {
        audio = new Audio(src);
        audio.preload = "auto";
      } catch (e) { audio = null; }
    }
    return audio;
  }
  mark.addEventListener("pointerenter", load);
  mark.addEventListener("focus", load);

  function animate() {
    mark.classList.remove("playing");
    void mark.offsetWidth;
    mark.classList.add("playing");
    if (timer) { clearTimeout(timer); }
    timer = setTimeout(function () {
      mark.classList.remove("playing");
      timer = null;
    }, 1950);
  }

  mark.addEventListener("click", function () {
    if (start) { clearTimeout(start); start = null; }
    var tune = load();
    if (!tune) { animate(); return; }
    var begun = false;
    function go() {
      if (begun) { return; }
      begun = true;
      tune.removeEventListener("playing", go);
      start = setTimeout(function () { start = null; animate(); }, LAG_MS);
    }
    tune.addEventListener("playing", go);
    try {
      tune.currentTime = 0;
      var p = tune.play();
      // blocked or failed sound: the letters still play
      if (p && p.catch) { p.catch(go); }
    } catch (e) { go(); }
    // a replay that is already playing may fire no new "playing" event
    if (!tune.paused && tune.readyState >= 3) { go(); }
    // a slow network does not hold the letters back for long
    setTimeout(go, 400);
  });
})();
