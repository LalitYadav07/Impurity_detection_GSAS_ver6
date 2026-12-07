from radar_pd_nova.source_folder_preview import describe_folders


def test_folder_hints_are_bounded_and_do_not_follow_symlinks(tmp_path):
    folder = tmp_path / 'shared' / 'one'
    folder.mkdir(parents=True)
    (folder / 'NOM_4.gsa').write_text('candidate')
    (folder / 'raw.nxs').write_text('ignored')
    (folder / 'nested').mkdir()
    (folder / 'nested' / 'NOM_5.gsa').write_text('nested')
    (tmp_path / 'shared' / 'linked').symlink_to(folder, target_is_directory=True)
    options = [{'title': 'Individual', 'value': 'shared/one'},
               {'title': 'Link', 'value': 'shared/linked'},
               {'title': 'Missing', 'value': 'shared/missing'}]
    rows = describe_folders(options, lambda value: tmp_path / value)
    assert '1 candidate .gsa' in rows[0]['title'] and 'NOM_4.gsa' in rows[0]['title']
    assert 'link not inspected' in rows[1]['title']
    assert 'folder unavailable' in rows[2]['title']
    bounded = describe_folders(options[:1], lambda value: tmp_path / value, limit=1)
    assert 'first 1 entries' in bounded[0]['title']
