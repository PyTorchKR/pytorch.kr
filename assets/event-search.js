(function () {
  var search = document.querySelector('.event-search');
  var rows = document.querySelectorAll('.event-directory .event-row, .material-event li');
  if (!rows.length) return;

  var input = search.querySelector('input');
  var reset = search.querySelector('.event-reset');
  var options = search.querySelectorAll('[data-filter]');
  var status = search.querySelector('[role="status"]');
  var sections = document.querySelectorAll('.material-event');
  var url = new URL(window.location.href);
  var media = '';
  input.value = url.searchParams.get('q') || '';
  options.forEach(function (option) {
    if (option.dataset.filter === url.searchParams.get('media')) media = option.dataset.filter;
    option.addEventListener('click', function () {
      media = option.dataset.filter;
      update();
    });
  });

  function filter() {
    var terms = input.value.trim().toLowerCase().split(/\s+/);
    var params = new URLSearchParams();
    if (input.value) params.set('q', input.value);
    if (media) params.set('media', media);
    options.forEach(function (option) {
      option.setAttribute('aria-pressed', option.dataset.filter === media);
    });
    var count = 0;
    rows.forEach(function (row) {
      var section = row.closest('.material-event');
      var header = section ? section.querySelector('header').textContent : '';
      var text = (header + ' ' + row.textContent).toLowerCase();
      var matchesMedia = !media || row.querySelector('[data-media="' + media + '"]');
      row.hidden = !matchesMedia || !terms.every(function (term) { return text.includes(term); });
      if (row.hidden) return;
      if (section) row.querySelector('a').search = params.toString();
      count++;
    });
    sections.forEach(function (section) {
      section.hidden = !section.querySelector('li:not([hidden])');
    });
    reset.hidden = !input.value && !media;
    status.textContent = count ? count + '건' : '검색 결과가 없습니다.';
    return params;
  }

  function update() {
    var params = filter();
    url.hash = '';
    url.searchParams.delete('q');
    url.searchParams.delete('media');
    params.forEach(function (value, key) { url.searchParams.set(key, value); });
    window.history.replaceState(window.history.state, '', url);
  }

  input.addEventListener('input', update);
  reset.addEventListener('click', function () {
    input.value = '';
    media = '';
    update();
    input.focus();
  });
  search.hidden = false;
  filter();
})();
