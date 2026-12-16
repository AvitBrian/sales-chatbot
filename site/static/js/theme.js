// Appearance: Auto follows the system setting; Light and Dark are remembered on this device.
// The saved choice is applied by a one-line script in the page head, before anything is drawn.
(function () {
  const button = document.getElementById('theme');
  const buttonText = document.getElementById('theme-label');
  const ORDER = ['auto', 'light', 'dark'];
  const SHOWN = { auto: 'Auto', light: 'Light', dark: 'Dark' };
  const SPOKEN = { auto: 'matches your system', light: 'light', dark: 'dark' };

  function show(mode) {
    if (mode === 'auto') {
      delete document.documentElement.dataset.theme;
    } else {
      document.documentElement.dataset.theme = mode;
    }
    button.dataset.mode = mode;
    buttonText.textContent = SHOWN[mode];
    button.setAttribute('aria-label', `Appearance: ${SPOKEN[mode]}. Click to change.`);
  }

  function remember(mode) {
    try {
      if (mode === 'auto') localStorage.removeItem('theme');
      else localStorage.setItem('theme', mode);
    } catch (error) {
      // Storage can be blocked, for example in a private window; the choice then lasts until reload.
    }
  }

  show(document.documentElement.dataset.theme || 'auto');
  button.addEventListener('click', () => {
    const next = ORDER[(ORDER.indexOf(button.dataset.mode) + 1) % ORDER.length];
    show(next);
    remember(next);
  });
})();
