/* AIO Local — additive UI behaviour: dropdown menus, right-click menus, ripple.
 * Loaded after app.js. It never owns application state; it only decorates the
 * markup that app.js already renders, so every existing control keeps working
 * even if this file fails to load. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  /* ------------------------------------------------ remembered sidebar state */
  const SIDEBAR_KEY = "aio.sidebarCollapsed";
  try {
    if (window.localStorage.getItem(SIDEBAR_KEY) === "1") {
      const app = $(".app");
      if (app) app.classList.add("sidebar-collapsed");
    }
  } catch { /* storage may be unavailable in private windows */ }

  document.addEventListener("click", (event) => {
    if (!event.target.closest("#sidebar-toggle")) return;
    try {
      const collapsed = $(".app") && $(".app").classList.contains("sidebar-collapsed");
      window.localStorage.setItem(SIDEBAR_KEY, collapsed ? "1" : "0");
    } catch { /* non-fatal */ }
  });

  /* ------------------------------------------------------------ dropdowns */
  function closeMenus(except) {
    $$("[data-menu]").forEach((panel) => {
      if (panel !== except) panel.hidden = true;
    });
  }

  document.addEventListener("click", (event) => {
    const toggle = event.target.closest("[data-menu-toggle]");
    if (toggle) {
      event.preventDefault();
      const anchor = toggle.closest(".menu-anchor") || toggle.parentElement;
      const panel = anchor ? anchor.querySelector("[data-menu]") : null;
      if (panel) {
        const willOpen = panel.hidden;
        closeMenus(panel);
        panel.hidden = !willOpen;
      }
      return;
    }
    const opener = event.target.closest("[data-menu-open]");
    if (opener) {
      const id = opener.getAttribute("data-menu-open");
      const panel = id ? document.getElementById(id) : null;
      if (panel) {
        const willOpen = panel.hidden;
        closeMenus(panel);
        panel.hidden = !willOpen;
        return;
      }
    }
    if (!event.target.closest("[data-menu]")) closeMenus(null);
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeMenus(null);
  });

  /* ---------------------------------------------------------- context menu */
  const ctx = document.createElement("div");
  ctx.className = "ctx-menu";
  ctx.hidden = true;
  document.body.appendChild(ctx);

  function openContextMenu(x, y, msg) {
    ctx.innerHTML =
      '<button type="button" class="menu-item" data-act="copy">Copy message</button>' +
      '<button type="button" class="menu-item" data-act="reply">Reply</button>' +
      '<div class="menu-sep"></div>' +
      '<button type="button" class="menu-item" data-act="select">Select all text</button>';
    ctx.hidden = false;
    ctx.style.left = "0px";
    ctx.style.top = "0px";
    const box = ctx.getBoundingClientRect();
    const pad = 8;
    ctx.style.left = Math.max(pad, Math.min(x, window.innerWidth - box.width - pad)) + "px";
    ctx.style.top = Math.max(pad, Math.min(y, window.innerHeight - box.height - pad)) + "px";

    ctx.onclick = (event) => {
      const item = event.target.closest("[data-act]");
      if (!item) return;
      const act = item.getAttribute("data-act");
      if (act === "copy") {
        const button = msg.querySelector("[data-copy]");
        if (button) button.click();
      } else if (act === "reply") {
        const button = msg.querySelector("[data-reply]");
        if (button) button.click();
      } else if (act === "select") {
        const content = msg.querySelector(".msg-content");
        if (content && window.getSelection) {
          const range = document.createRange();
          range.selectNodeContents(content);
          const selection = window.getSelection();
          selection.removeAllRanges();
          selection.addRange(range);
        }
      }
      ctx.hidden = true;
    };
  }

  document.addEventListener("contextmenu", (event) => {
    const msg = event.target.closest(".msg");
    if (!msg) return;
    // Respect a real selection: let the native menu copy it.
    const selection = window.getSelection();
    if (selection && !selection.isCollapsed && selection.toString().trim()) return;
    event.preventDefault();
    openContextMenu(event.clientX, event.clientY, msg);
  });

  document.addEventListener("click", () => { ctx.hidden = true; });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") ctx.hidden = true;
  });

  /* --------------------------------------------------------------- ripple */
  document.addEventListener("pointerdown", (event) => {
    const button = event.target.closest(".btn");
    if (!button || button.disabled) return;
    const rect = button.getBoundingClientRect();
    const size = Math.max(rect.width, rect.height);
    const dot = document.createElement("span");
    dot.className = "ripple";
    dot.style.width = size + "px";
    dot.style.height = size + "px";
    dot.style.left = event.clientX - rect.left - size / 2 + "px";
    dot.style.top = event.clientY - rect.top - size / 2 + "px";
    button.appendChild(dot);
    window.setTimeout(() => dot.remove(), 560);
  });
})();
