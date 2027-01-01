"use strict";
(() => {
  const tip = document.getElementById("tip");
  const [value, detail] = tip.children;
  const show = (bar) => {
    const [first, second] = bar.dataset.tip.split("|");
    value.textContent = first;
    detail.textContent = second;
    tip.hidden = false;
    const box = bar.getBoundingClientRect();
    const left = box.left + box.width / 2 - tip.offsetWidth / 2;
    const limit = document.documentElement.clientWidth - tip.offsetWidth - 8;
    tip.style.left = `${Math.max(8, Math.min(left, limit))}px`;
    const above = box.top - tip.offsetHeight - 6;
    tip.style.top = `${above < 8 ? box.bottom + 6 : above}px`;
  };
  const hide = () => { tip.hidden = true; };
  for (const bar of document.querySelectorAll("[data-tip]")) {
    bar.addEventListener("pointerenter", () => show(bar));
    bar.addEventListener("pointerleave", hide);
    bar.addEventListener("focus", () => show(bar));
    bar.addEventListener("blur", hide);
  }
  addEventListener("scroll", hide, { passive: true });
  addEventListener("keydown", (event) => { if (event.key === "Escape") hide(); });
})();
