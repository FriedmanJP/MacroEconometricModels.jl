// MacroEconometricModels.jl — Zero-FOUC Academic Econometric Manual theme controller
// Licensed under GPL-3.0-only. See LICENSE for details.
(function () {
    "use strict";

    var STORAGE_KEY = "documenter-theme";
    var toggleBtn = null;

    function readStoredMode() {
        try {
            if (!window.localStorage) return null;
            var v = window.localStorage.getItem(STORAGE_KEY);
            if (v === "documenter-dark") return "dark";
            if (v === "documenter-light") return "light";
        } catch (_) {}
        return null;
    }

    function prefersDark() {
        return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    }

    function resolveInitialMode() {
        var stored = readStoredMode();
        return stored !== null ? stored : (prefersDark() ? "dark" : "light");
    }

    function syncButton() {
        if (!toggleBtn) return;
        var dark = document.documentElement.getAttribute("data-theme") === "dark";
        toggleBtn.setAttribute("aria-pressed", dark ? "true" : "false");
        toggleBtn.title = dark ? "Switch to light theme" : "Switch to dark theme";
        toggleBtn.innerHTML = dark
            ? '<span class="fa-solid fa-sun" aria-hidden="true"></span>'
            : '<span class="fa-solid fa-moon" aria-hidden="true"></span>';
    }

    function applyMode(mode, persist) {
        var docTheme = mode === "dark" ? "documenter-dark" : "documenter-light";
        var root = document.documentElement;
        root.setAttribute("data-theme", mode);
        root.className = mode === "dark" ? "theme--documenter-dark" : "";

        var sheets = document.styleSheets;
        for (var i = 0; i < sheets.length; i++) {
            var node = sheets[i].ownerNode;
            if (!node) continue;
            var name = node.getAttribute("data-theme-name");
            if (!name) continue;
            sheets[i].disabled = name !== docTheme;
        }

        if (persist) {
            try {
                if (window.localStorage) {
                    window.localStorage.setItem(STORAGE_KEY, docTheme);
                }
            } catch (_) {}
        }
        syncButton();
    }

    // Synchronous pre-paint boot in <head>: zero FOUC, zero localStorage pollution
    applyMode(resolveInitialMode(), false);

    // Track OS theme changes dynamically until the user manually clicks the toggle
    if (window.matchMedia) {
        var mq = window.matchMedia("(prefers-color-scheme: dark)");
        var onChange = function (e) {
            if (readStoredMode() !== null) return;
            applyMode(e.matches ? "dark" : "light", false);
        };
        if (mq.addEventListener) {
            mq.addEventListener("change", onChange);
        } else if (mq.addListener) {
            mq.addListener(onChange);
        }
    }

    document.addEventListener("DOMContentLoaded", function () {
        var settingsBtn = document.getElementById("documenter-settings-button");
        if (settingsBtn) settingsBtn.style.display = "none";

        toggleBtn = document.createElement("button");
        toggleBtn.type = "button";
        toggleBtn.className = "docs-navbar-link";
        toggleBtn.setAttribute("aria-label", "Toggle light or dark theme");
        toggleBtn.addEventListener("click", function () {
            var cur = document.documentElement.getAttribute("data-theme");
            applyMode(cur === "dark" ? "light" : "dark", true);
        });

        var docsRight = document.querySelector(".docs-right");
        if (docsRight) {
            if (settingsBtn && settingsBtn.parentNode === docsRight) {
                docsRight.insertBefore(toggleBtn, settingsBtn);
            } else {
                docsRight.appendChild(toggleBtn);
            }
        }
        syncButton();
    });
})();
