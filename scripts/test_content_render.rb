#!/usr/bin/env ruby
# Exercise actual Liquid templates in a tiny isolated Jekyll fixture site.
require 'jekyll'
require 'tmpdir'
require 'fileutils'
require 'yaml'

root = File.expand_path('..', __dir__)
Dir.mktmpdir('pytorchkr-render-') do |dir|
  %w[_layouts _includes _events _groups _projects _data events projects groups].each { |name| FileUtils.mkdir_p(File.join(dir, name)) }
  %w[event activity].each { |name| FileUtils.cp(File.join(root, "_layouts/#{name}.html"), File.join(dir, '_layouts')) }
  %w[session session_links content_links event_list event_status event_search home_activity activity_card section_hero nav main_menu mobile_menu dropdown_links footer open_graph_and_meta activity_directory activity_relations event_navigation material_list].each { |name| FileUtils.cp(File.join(root, "_includes/#{name}.html"), File.join(dir, '_includes')) }
  File.write(File.join(dir, '_layouts/general.html'), '{% if page.hero_image %}{% include section_hero.html %}{% endif %}{{ content }}')
  File.write(File.join(dir, '_layouts/default.html'), '{% include nav.html %}{{ content }}{% include footer.html %}')
  %w[quick_start_module analytics footer_scripts].each { |name| File.write(File.join(dir, "_includes/#{name}.html"), '') }
  FileUtils.cp(File.join(root, 'index.html'), dir)
  File.write(File.join(dir, 'all-events.html'), "---\n---\n{% include event_list.html limit=20 %}")
  File.write(File.join(dir, 'metadata.html'), "---\n---\n{% include open_graph_and_meta.html %}")
  FileUtils.cp(File.join(root, '_data/navigation.yml'), File.join(dir, '_data'))
  %w[projects groups].each do |name|
    FileUtils.cp_r(Dir.glob(File.join(root, name, '*')), File.join(dir, name))
    4.times do |i|
      data = { 'uid' => "#{name}-#{i}", 'title' => "#{name} #{i}", 'summary' => 'Fixture', 'order' => i, 'featured' => i < 3, 'group_type' => (i == 3 ? 'series' : 'community') }
      data['group_ids'] = ['groups-0'] if name == 'projects' && i == 0
      data['action'] = { 'title' => 'Join', 'url' => "https://example.org/join/#{name}", 'description' => 'First step' } if i == 0
      File.write(File.join(dir, "_#{name}/#{name}-#{i}.md"), data.to_yaml + "---\n")
    end
    File.write(File.join(dir, "_#{name}/hidden.md"), { 'title' => 'Hidden activity', 'published' => false }.to_yaml + "---\n")
  end
  FileUtils.cp_r(Dir.glob(File.join(root, 'events/*')), File.join(dir, 'events'))
  config = { 'source' => dir, 'destination' => File.join(dir, '_site'), 'baseurl' => '/preview', 'timezone' => 'Asia/Seoul',
    'collections' => %w[events projects groups features].to_h { |name| [name, { 'output' => true, 'permalink' => "/#{name}/:path/" }] },
    'defaults' => YAML.safe_load(File.read(File.join(root, '_config.yml')))['defaults'] }
  session = { 'uid' => 'talk', 'title' => 'Public talk', 'speakers' => [{ 'name' => 'Example speaker' }], 'video' => { 'state' => 'public', 'youtube_id' => 'aV2lNdf1UHc', 'start_seconds' => 90 }, 'slides' => { 'state' => 'public', 'url' => 'https://example.org/slides.pdf', 'size_bytes' => 10485760, 'format' => 'pdf' } }
  write = lambda do |uid, extra|
    data = { 'uid' => uid, 'title' => uid, 'summary' => 'Fixture', 'event_date' => '2099-10-14', 'event_status' => 'scheduled', 'last_verified_at' => '2026-10-02' }.merge(extra)
    File.write(File.join(dir, "_events/#{uid}.md"), data.to_yaml + "---\nFixture body\n")
  end
  write.call('future', { 'group_ids' => ['groups-0'], 'project_ids' => ['projects-0'], 'sessions' => [session], 'registration' => { 'url' => 'https://example.org/register', 'closes_at' => '2099-10-13T23:59:00+09:00' } })
  write.call('cancelled', { 'event_status' => 'cancelled', 'registration' => { 'url' => 'https://example.org/register', 'closes_at' => '2099-10-13T23:59:00+09:00' } })
  write.call('postponed', { 'event_status' => 'postponed' })
  write.call('past-unconfirmed', { 'event_date' => '2000-01-01', 'registration' => { 'url' => 'https://example.org/register', 'closes_at' => '2000-01-01T00:00:00+09:00' } })
  write.call('not-open', { 'registration' => { 'url' => 'https://example.org/register', 'opens_at' => '2099-10-01T00:00:00+09:00', 'closes_at' => '2099-10-13T23:59:00+09:00' } })
  write.call('early-closed', { 'registration' => { 'url' => 'https://example.org/register', 'status' => 'closed', 'closes_at' => '2099-10-13T23:59:00+09:00' } })
  write.call('draft-secret', { 'published' => false, 'sessions' => [session], 'group_ids' => ['groups-0'] })
  write.call('limited', { 'event_date' => '2000-01-01', 'event_status' => 'held', 'recording' => 'limited' })
  write.call('no-media', { 'event_date' => '2099-11-01', 'sessions' => [{ 'uid' => 'talk', 'title' => 'No media' }] })
  write.call('slides-only', { 'event_date' => '2000-01-01', 'sessions' => [{ 'uid' => 'talk', 'title' => 'Slides only', 'speakers' => [{ 'name' => 'Past speaker' }], 'slides' => { 'state' => 'public', 'url' => 'https://example.org/slides-only.pdf' } }] })
  write.call('private', { 'sessions' => [{ 'uid' => 'talk', 'title' => 'Private talk', 'video' => { 'state' => 'private' }, 'slides' => { 'state' => 'private' } }] })
  Jekyll::Site.new(Jekyll.configuration(config)).process
  read = ->(uid) { File.read(File.join(dir, "_site/events/#{uid}/index.html")) }
  assert = ->(test, label) { raise label unless test }
  future = read.call('future')
  assert.call(future.include?('참가 신청하기') && future.include?('data-registration-closes'), 'future registration absent')
  assert.call(future.include?('watch?v=aV2lNdf1UHc&amp;t=90s') && future.include?('slides.pdf') && future.include?('10.0 MB'), 'media pairing missing')
  assert.call(future.include?('<iframe src="https://www.youtube-nocookie.com/embed/aV2lNdf1UHc?start=90"') && future.include?('loading="lazy"'), 'inline lazy player or start time missing')
  assert.call(!future.include?('<details') && !future.include?('autoplay='), 'player must be visible without autoplay')
  assert.call(future.include?('title="발표 영상: Public talk"'), 'player accessible title missing')
  %w[no-media private limited].each { |uid| assert.call(!read.call(uid).include?('<iframe'), "#{uid}: unavailable video embedded") }
  %w[events/future projects/projects-0 groups/groups-0].each do |name|
    detail = File.read(File.join(dir, "_site/#{name}/index.html"))
    assert.call(detail.scan('<h1>').size == 1 && detail.include?('class="section-hero-image" src="/preview/assets/'), "#{name}: detail hero missing or heading duplicated")
  end
  assert.call(future.include?('href="/preview/events/"'), 'baseurl not honored')
  %w[groups/groups-0 projects/projects-0].each do |name|
    related = File.read(File.join(dir, "_site/#{name}/index.html"))
    assert.call(related.include?('href="/preview/events/future/"'), "#{name}: a linked event did not appear automatically")
    assert.call(future.include?("href=\"/preview/#{name}/\""), "future: related #{name} link missing")
  end
  %w[cancelled past-unconfirmed not-open early-closed].each { |uid| assert.call(!read.call(uid).include?('참가 신청하기'), "#{uid}: invalid signup CTA") }
  assert.call(read.call('past-unconfirmed').include?('지난 일정'), 'past date inferred as held')
  assert.call(read.call('no-media').include?('등록된 신청 링크가 없습니다'), 'unannounced registration missing')
  %w[future cancelled postponed limited].each { |uid| assert.call(!read.call(uid).include?('등록된 신청 링크가 없습니다'), "#{uid}: misleading signup status") }
  assert.call(read.call('limited').include?('음성이 녹음되지'), 'audio failure notice missing')
  %w[no-media private].each { |uid| assert.call(!read.call(uid).include?('YouTube에서 보기') && !read.call(uid).include?('slides.pdf'), "#{uid}: media button leaked") }
  assert.call(read.call('private').include?('비공개'), 'private state notice missing')
  index = File.read(File.join(dir, '_site/events/index.html'))
  archive = File.read(File.join(dir, '_site/events/archive/index.html'))
  materials = File.read(File.join(dir, '_site/events/materials/index.html'))
  upcoming = index.match(/id="upcoming".*?<\/section>/m)[0]
  assert.call(archive.include?('/events/past-unconfirmed/') && !upcoming.include?('/events/past-unconfirmed/'), 'past events mixed into upcoming list')
  assert.call(!upcoming.match?(%r{/events/(cancelled|postponed)/}), 'changed dates shown as upcoming')
  assert.call(index.include?('id="past"') && index.include?('id="series"'), 'archive or series navigation anchor missing')
  assert.call(archive.include?('/events/slides-only/#sessions') && read.call('slides-only').include?('id="sessions"'), 'archive shortcut to slides missing')
  assert.call(archive.include?('발표자료 1건') && !archive.include?('영상 1건'), 'archive advertises a missing video')
  assert.call(archive.include?('/preview/events/slides-only/#session-talk') && archive.include?('Past speaker'), 'archive speaker shortcut missing')
  assert.call(materials.scan('data-media="video"').size == 1 && materials.scan('data-media="slides"').size == 2, 'public media links missing or duplicated')
  assert.call(materials.include?('watch?v=aV2lNdf1UHc&amp;t=90s') && materials.include?('발표자료 PDF · 10.0 MB'), 'direct media links lost format or start time')
  assert.call(upcoming.include?('영상 1건 · 발표자료 1건'), 'paired video and slides not labeled')
  assert.call(!archive.include?('/events/limited/#sessions'), 'empty materials shortcut')
  %w[future slides-only].each do |uid|
    assert.call(read.call(uid).include?("href=\"/preview/events/materials/#material-#{uid}--talk\""), "#{uid}: session return link missing")
    assert.call(materials.include?("id=\"material-#{uid}--talk\" tabindex=\"-1\""), "#{uid}: focusable material destination missing")
  end
  %w[private no-media].each { |uid| assert.call(!read.call(uid).include?('발표 목록으로 돌아가기'), "#{uid}: return link has no public destination") }
  %w[future past-unconfirmed cancelled postponed no-media].each do |uid|
    tabs = read.call(uid).match(/<nav class="content-tabs".*?<\/nav>/m)[0]
    %w[/events/ /events/materials/ /events/archive/].each { |path| assert.call(tabs.include?("href=\"/preview#{path}\""), "#{uid}: event navigation missing") }
    assert.call(!tabs.include?('aria-current="page"'), "#{uid}: detail falsely marks a listing as current")
  end
  assert.call(materials.include?('/preview/events/future/#session-talk') && !materials.include?('Private talk') && !materials.include?('No media'), 'public materials missing or unavailable materials leaked')
  assert.call(index.include?('/events/future/') && index.include?('취소·일정 변경 안내') && index.include?('/events/cancelled/') && index.include?('/events/postponed/'), 'future or changed event disappeared')
  series = index.match(/<h2>행사 시리즈<\/h2>(.*?)<\/section>/m)[1]
  assert.call(series.include?('/groups/groups-3/') && !series.include?('/groups/groups-0/'), 'event series mixed with community groups')
  assert.call(!index.include?('draft-secret') && !File.exist?(File.join(dir, '_site/events/draft-secret/index.html')), 'unpublished event leaked')
  home = File.read(File.join(dir, '_site/index.html'))
  assert.call(home.include?('https://tutorials.pytorch.kr/beginner/basics/intro.html') && home.include?('/preview/get-started/locally/'), 'learning and installation paths missing')
  project_section = home.match(/id="home-projects">(.*?)<\/section>/m)[1]
  featured = project_section.scan(/<article [^>]+>.*?<\/article>/m).reject { |row| row.match?(/<article [^>]+ hidden>/) }
  assert.call(featured.size == 3, 'homepage must show three public projects by default')
  assert.call(featured.map { |row| row[/<h3><a href="([^"]+)"/, 1] }.uniq.size == 3, 'homepage projects must be distinct')
  assert.call(project_section.include?('/projects/projects-3/') && !home.include?('Hidden activity'), 'project filter must expose all public projects')
  group_section = home.match(/id="home-groups">(.*?)<\/section>/m)[1]
  assert.call(group_section.include?('/preview/groups/groups-0/') && !group_section.include?('/groups/groups-3/'), 'homepage groups mixed with series')
  assert.call(group_section.include?('/preview/projects/projects-0/') && group_section.include?('/preview/events/future/'), 'group card must lead to a project and the next event')
  stats = home.match(/class="activity-stats".*?<\/div>/m)[0]
  assert.call(stats.scan(/<strong>(\d+)<\/strong>/).flatten == %w[3 4 10 2], 'public counts include drafts, series, or double-count mixed media')
  assert.call(stats.scan(/aria-controls="([^"]+)"/).flatten.all? { |id| home.include?("id=\"#{id}\"") }, 'filter target missing')
  talks = home.match(/id="home-talks">(.*?)<\/section>/m)[1]
  samples = talks.scan(/<a class="activity-link" [^>]+>/).reject { |row| row.include?(' hidden>') }
  assert.call(samples.size == 2, 'events without public media must not use up presentation slots')
  assert.call(talks.include?('/preview/events/future/#session-talk') && !talks.include?('Private talk'), 'public presentation shortcut missing or unavailable talk visible')
  history = home.match(/id="home-history">(.*?)<\/section>/m)[1]
  assert.call(history.include?('Example speaker') && !home.include?('draft-secret'), 'search index missing speaker or includes draft')
  recent = history.scan(/<a class="activity-link" [^>]+>/).reject { |row| row.include?(' hidden>') }
  assert.call(recent.size == 3 && recent.any? { |row| row.include?('/events/past-unconfirmed/') }, 'recent records absent')
  event_section = home.match(/id="home-events".*?<\/section>/m)[0]
  assert.call(event_section.scan('class="event-spotlight"').size == 3, 'homepage must show three upcoming events')
  all_events = File.read(File.join(dir, '_site/all-events.html'))
  dates = all_events.scan(/class="event-date" datetime="([^"]+)"/).flatten
  assert.call(dates == dates.sort.reverse && dates.include?('2000-01-01') && dates.include?('2099-11-01'), 'combined list must include past and future events in descending date order')
  assert.call(!event_section.include?('/events/cancelled/') && !event_section.include?('/events/postponed/') && !event_section.include?('/events/past-unconfirmed/'), 'homepage mixed past or changed events into upcoming events')
  upcoming_dates = event_section.scan(/class="event-date" datetime="([^"]+)"/).flatten
  assert.call(upcoming_dates == upcoming_dates.sort, 'homepage upcoming events are not chronological')
  navigation = home.scan(/<nav class="main-menu".*?<\/nav>/m)
  assert.call(navigation.size == 2, 'desktop or mobile navigation missing')
  footer = home.match(/<nav class="footer-links-wrapper".*?<\/nav>/m)[0]
  navigation.each do |menu|
    assert.call(menu.scan(/href="([^"]+)"/) == footer.scan(/href="([^"]+)"/), 'header and footer destinations differ')
    { 'learn' => '/get-started/locally/', 'join' => '/groups/', 'contribute' => '/projects/all/', 'library' => '/events/materials/', 'news' => '/blog', 'about' => '/#activity' }.each do |key, path|
      panel = menu.match(/id="(?:desktop|mobile)-menu-#{key}".*?<\/div>/m)
      assert.call(panel && panel[0].include?("href=\"/preview#{path}\""), "#{key}: missing task destination")
    end
    assert.call(menu.scan('class="nav-hint"').size == 6 && menu.include?('class="nav-action" href="https://discuss.pytorch.kr/c/qna/5"'), 'menu hints or direct help link missing')
    %w[projects groups events events/materials events/archive].each { |name| assert.call(menu.include?("href=\"/preview/#{name}/\""), "#{name} direct navigation missing") }
    assert.call(menu.include?('/preview/#activity') && menu.include?('/preview/events/#series'), 'overview or series shortcut absent')
    assert.call(!menu.include?('/projects/projects-') && !menu.include?('/groups/groups-'), 'detail links mixed into global navigation')
  end
  %w[projects groups].each do |collection|
    listing = File.read(File.join(dir, "_site/#{collection}/index.html"))
    all = File.read(File.join(dir, "_site/#{collection}/all/index.html"))
    detail = File.read(File.join(dir, "_site/#{collection}/#{collection}-0/index.html"))
    assert.call(detail.include?('First step') && [listing, all, detail, home].all? { |html| html.include?("https://example.org/join/#{collection}") }, "#{collection}: participation route missing")
    assert.call(listing.include?("/#{collection}/#{collection}-0/") && !listing.include?("/#{collection}/#{collection}-3/"), 'featured selection ignored')
    assert.call(all.include?("/#{collection}/#{collection}-3/") && !all.include?('Hidden activity'), 'archive dropped a public record or leaked a draft')
    assert.call(!home.include?("menu-#{collection}"), 'individual activities remain in global dropdowns')
  end
  %w[projects groups].each do |collection|
    [0, 3].each do |i|
      detail = File.read(File.join(dir, "_site/#{collection}/#{collection}-#{i}/index.html"))
      breadcrumb = detail.match(/<nav class="content-breadcrumb".*?<\/nav>/m)[0]
      assert.call(breadcrumb.include?("href=\"/preview/#{collection}/all/#activity-#{collection}--#{collection}-#{i}\""), "#{collection}-#{i}: full directory return path missing")
    end
  end
  group = File.read(File.join(dir, '_site/groups/groups-0/index.html'))
  project = File.read(File.join(dir, '_site/projects/projects-0/index.html'))
  assert.call(group.include?('/preview/projects/projects-0/') && project.include?('/preview/groups/groups-0/'), 'bidirectional project-group relationship missing')
  assert.call(group.include?('id="related-events"') && project.include?('id="related-events"'), 'event relationship anchor missing')
  assert.call(File.read(File.join(dir, '_site/projects/index.html')).include?('/preview/groups/groups-0/'), 'project directory omitted the contributing group')
  %w[projects groups events].each do |name|
    listing = File.read(File.join(dir, "_site/#{name}/index.html"))
    assert.call(listing.scan('<h1>').size == 1 && listing.include?('class="section-hero-image" src="/preview/assets/'), "#{name} photo hero missing")
  end

  original_environment = ENV['JEKYLL_ENV']
  begin
    %w[production preview].each do |environment|
      ENV['JEKYLL_ENV'] = environment
      Jekyll::Site.new(Jekyll.configuration(config)).process
      metadata = File.read(File.join(dir, '_site/metadata.html'))
      landing = File.read(File.join(dir, '_site/index.html'))
      assert.call(landing.include?('https://discuss.pytorch.kr/c/qna/5'), 'forum shortcut missing')
      assert.call(landing.include?('id="community-topics-list"') == (environment == 'production'), 'preview needs static forum links, production needs the feed')
      expected = environment == 'preview' ? 'noindex, nofollow' : 'index, follow, max-image-preview:large'
      assert.call(metadata.include?("<meta name=\"robots\" content=\"#{expected}\" />"), "#{environment}: incorrect indexing policy")
      assert.call(metadata.scan('name="robots"').size == 1, "#{environment}: conflicting indexing directives")
    end
  ensure
    ENV['JEKYLL_ENV'] = original_environment
  end

  %w[future not-open early-closed no-media private].each { |uid| FileUtils.rm(File.join(dir, "_events/#{uid}.md")) }
  Jekyll::Site.new(Jekyll.configuration(config)).process
  home = File.read(File.join(dir, '_site/index.html'))
  empty = home.match(/id="home-events".*?<\/section>/m)[0]
  assert.call(empty.include?('등록된 예정 행사가 없습니다.') && empty.include?('/preview/groups/') && empty.include?('/preview/events/materials/'), 'empty schedule lacks alternative paths')
  assert.call(home.match(/id="home-history".*?<\/section>/m)[0].include?('/events/slides-only/') && !empty.match?(%r{/events/(cancelled|postponed)/}), 'empty schedule lost recent records or advertised a changed event')
end
puts 'Content rendering: future, changed, draft, registration, video/slides and missing-media, photo headers, activity directories, relationships, public materials, direct navigation, search index and homepage limits passed.'
