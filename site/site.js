/* The theme toggle, like the sun button in the app's corner: dark or light,
   remembered for next time, otherwise the system's choice. */
(function () {
  "use strict";

  var root = document.documentElement;
  var button = document.querySelector("button.theme");
  var logo = document.querySelector("img.logo");
  var source = document.querySelector(".mark source");
  // the script picks the logo from here on, so the <picture> fallback for
  // visitors without JavaScript steps aside
  if (source) { source.remove(); }
  var system = window.matchMedia("(prefers-color-scheme: light)");

  function current() {
    var picked = root.getAttribute("data-theme");
    if (picked) { return picked; }
    return system.matches ? "light" : "dark";
  }

  function show() {
    var theme = current();
    if (logo) { logo.src = logo.getAttribute("data-" + theme); }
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

/* Clicking the arpeggio logo replays the app's Am7 jingle and letter glow. */
(function () {
  "use strict";

  var mark = document.querySelector("button.mark");
  if (!mark) { return; }
  var src = mark.getAttribute("data-tune");
  var audio = null;
  var timer = null;

  mark.addEventListener("click", function () {
    if (src) {
      try {
        if (!audio) { audio = new Audio(src); }
        audio.currentTime = 0;
        var p = audio.play();
        if (p && p.catch) { p.catch(function () {}); }
      } catch (e) {}
    }
    mark.classList.remove("playing");
    void mark.offsetWidth;
    mark.classList.add("playing");
    if (timer) { clearTimeout(timer); }
    timer = setTimeout(function () {
      mark.classList.remove("playing");
      timer = null;
    }, 1950);
  });
})();
