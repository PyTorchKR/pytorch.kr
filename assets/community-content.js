function refreshRegistrationLinks() {
  document.querySelectorAll('[data-registration-closes]').forEach(function (link) {
    if (Date.now() >= Date.parse(link.dataset.registrationCloses)) {
      link.textContent = '참가 안내 보기 →';
      link.classList.add('content-button-secondary');
      link.removeAttribute('data-registration-closes');
    }
  });
}
refreshRegistrationLinks();
setInterval(refreshRegistrationLinks, 60000);

// Carry only the material filters back to the talk that opened this page.
(function () {
  if (!window.location.hash.startsWith('#session-')) return;
  var session = document.getElementById(window.location.hash.slice(1));
  var returnLink = session && session.querySelector('.session-return a');
  if (!returnLink) return;
  var filters = new URLSearchParams(window.location.search);
  var destination = new URL(returnLink.href);
  ['q', 'media'].forEach(function (key) {
    if (filters.has(key)) destination.searchParams.set(key, filters.get(key));
  });
  returnLink.href = destination.href;
})();
