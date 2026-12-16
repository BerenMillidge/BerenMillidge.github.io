/* Set the theme before first paint; mount the button when the DOM is ready. */
(function () {
  'use strict';

  const root = document.documentElement;
  const key = 'beren-theme';
  const system = window.matchMedia('(prefers-color-scheme: dark)');
  let button;
  let preference = readPreference();

  function readPreference() {
    try {
      const value = localStorage.getItem(key);
      if (value === 'light' || value === 'dark') return value;
    } catch (_) { /* Storage may be blocked. */ }
    return null;
  }

  function applyTheme() {
    const theme = preference || (system.matches ? 'dark' : 'light');
    root.setAttribute('data-theme', theme);
    if (!button) return;

    const dark = theme === 'dark';
    const action = dark ? 'Switch to light mode' : 'Switch to dark mode';
    button.setAttribute('aria-label', action);
    button.title = action;
    button.querySelector('.theme-toggle-label').textContent = dark ? 'Light mode' : 'Dark mode';
  }

  applyTheme();

  document.addEventListener('DOMContentLoaded', function () {
    const nav = document.querySelector('#main-navbar .navbar-nav');
    if (!nav) return;

    const item = document.createElement('li');
    button = document.createElement('button');
    button.type = 'button';
    button.id = 'theme-toggle';
    // Inline icons avoid another font or dependency.
    button.innerHTML =
      '<svg class="theme-moon" aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.9 13.35A9 9 0 0 1 10.65 3.1 9 9 0 1 0 20.9 13.35Z"/></svg>' +
      '<svg class="theme-sun" aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42m0-14.14-1.42 1.42M6.35 17.65l-1.42 1.42"/></svg>' +
      '<span class="theme-toggle-label"></span>';
    button.addEventListener('click', function () {
      preference = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem(key, preference); } catch (_) { /* Still works for this page. */ }
      applyTheme();
    });
    applyTheme();
    item.appendChild(button);
    nav.appendChild(item);
  });

  // Follow OS changes only until the reader chooses a theme.
  if (system.addEventListener) system.addEventListener('change', applyTheme);
  else if (system.addListener) system.addListener(applyTheme);

  // Keep multiple open tabs in sync.
  window.addEventListener('storage', function (event) {
    if (event.key === key || event.key === null) {
      preference = readPreference();
      applyTheme();
    }
  });
}());
