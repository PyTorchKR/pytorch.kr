(function () {
  var search = document.querySelector('.event-search');
  var rows = document.querySelectorAll('.event-directory .event-row, .material-event li');
  if (!rows.length) return;

  var input = search.querySelector('input');
  var reset = search.querySelector('button');
  var status = search.querySelector('[role="status"]');
  var sections = document.querySelectorAll('.material-event');

  function filter() {
    var terms = input.value.trim().toLowerCase().split(/\s+/);
    var count = 0;
    rows.forEach(function (row) {
      var section = row.closest('.material-event');
      var header = section ? section.querySelector('header').textContent : '';
      var text = (header + ' ' + row.textContent).toLowerCase();
      row.hidden = !terms.every(function (term) { return text.includes(term); });
      if (!row.hidden) count++;
    });
    sections.forEach(function (section) {
      section.hidden = !section.querySelector('li:not([hidden])');
    });
    reset.hidden = !input.value;
    status.textContent = count ? count + '건' : '검색 결과가 없습니다.';
  }

  input.addEventListener('input', filter);
  reset.addEventListener('click', function () {
    input.value = '';
    filter();
    input.focus();
  });
  search.hidden = false;
  filter();
})();
