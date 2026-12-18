(function () {
  var area = document.getElementById('activity');
  var search = area.querySelector('.activity-search');
  var input = search.querySelector('input');
  var reset = search.querySelector('button');
  var filters = area.querySelector('.activity-stats');
  var status = area.querySelector('[role="status"]');
  var overview = area.querySelector('.activity-overview');
  var buttons = filters.querySelectorAll('button');
  var active = buttons[0];
  function normalize(text) {
    return text.toLowerCase().replace(/[.·_-]/g, ' ').replace(/\s+/g, ' ').trim();
  }

  var sections = Array.from(buttons).slice(1).map(function (button) {
    var panel = document.getElementById(button.getAttribute('aria-controls'));
    var rows = Array.from(panel.querySelectorAll('[data-result]')).map(function (row) {
      return { element: row, featured: !row.hidden, text: normalize(row.dataset.result + ' ' + row.textContent) };
    });
    return { button: button, panel: panel, rows: rows };
  });

  function update() {
    var query = normalize(input.value);
    var terms = query.split(/\s+/);
    var all = active === buttons[0];
    var summary = all && !query;
    var total = 0;
    overview.classList.toggle('is-summary', summary);
    buttons[0].textContent = query ? '전체 결과' : '한눈에 보기';
    buttons.forEach(function (button) { button.setAttribute('aria-pressed', button === active); });
    sections.forEach(function (section) {
      var count = 0;
      section.rows.forEach(function (row) {
        var match = terms.every(function (term) { return row.text.includes(term); });
        row.element.hidden = !match || (summary && !row.featured);
        if (match) count++;
      });
      section.button.querySelector('strong').textContent = count;
      section.panel.hidden = (!all && active !== section.button) || (!summary && !count);
      if (!section.panel.hidden) total += count;
    });
    area.querySelector('#home-history h3').textContent = summary ? '최근 행사' : '행사 일정과 기록';
    reset.hidden = !input.value && all;
    status.textContent = summary ? '' : total ? total + '건' : '검색 결과가 없습니다. 다른 검색어나 항목을 선택해 주세요.';
  }

  buttons.forEach(function (button) {
    button.addEventListener('click', function () { active = button; update(); });
  });
  input.addEventListener('input', update);
  reset.addEventListener('click', function () {
    active = buttons[0];
    input.value = '';
    update();
    input.focus();
  });
  filters.hidden = search.hidden = false;
  update();
})();
