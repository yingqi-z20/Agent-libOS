from agent_libos.api.tui.ui_review import ReviewDocument


def test_git_file_sections_handle_quoting_and_special_paths_without_following_them() -> None:
    patch = ('Staged\ndiff --git "a/\\344\\270\\255 x" "b/\\344\\270\\255 x"\n'
             'Binary files "a/\\344\\270\\255 x" and "b/\\344\\270\\255 x" differ\n'
             'Unstaged\ndiff --git a/old name b/new name\nsimilarity index 100%\n'
             'rename from old name\nrename to new name\n[diff truncated]\n'
             'Untracked\nStaged\nfile name\n[status truncated]')
    doc = ReviewDocument.parse(patch, workspace=True)
    assert [(f.group, f.path) for f in doc.files] == [
        ("Staged", "中 x"), ("Unstaged", "new name"), ("Untracked", "Staged"), ("Untracked", "file name"),
    ]
    assert "Binary files" in doc.text[doc.files[0].start:doc.files[0].end]
    assert "[diff truncated]" in doc.text[doc.files[1].start:doc.files[1].end]
    assert doc.text.endswith("[status truncated]")


def test_turn_sections_preserve_uncertainty_and_ignore_header_like_hunk_content() -> None:
    patch = ("[partial workspace snapshot]\n[modified] a\n--- a/a\n+++ b/a\n@@\n"
             "+[added] pretend\n [binary changed] pretend\n[added, contents unavailable] b\n"
             "[unable to compare fully]\nambiguous\n[modified] also ambiguous\n")
    doc = ReviewDocument.parse(patch, workspace=False)
    assert [f.path for f in doc.files] == ["a", "b"]
    assert "[added] pretend" in doc.text[doc.files[0].start:doc.files[0].end]
    assert doc.text[doc.files[1].start:doc.files[1].end] == "[added, contents unavailable] b\n"
    assert doc.text == patch
    unavailable = "Turn changes unavailable (baseline missing or content not retained)"
    assert ReviewDocument.parse(unavailable, workspace=False) == ReviewDocument(unavailable, ())
