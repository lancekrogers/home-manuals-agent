from evals.extraction_quality import load_cases, score


def test_exact_text_scores_one():
    assert (
        score("Lumens 2400lm\nModel H60A1", ["Model H60A1", "Lumens 2400lm"])["score"]
        == 1
    )


def test_token_mismatch_is_caught_where_substring_would_pass():
    result = score(
        "| Main Light Displaying Technology | RGBWWW |",
        ["Main Light Displaying Technology RGBWW"],
    )
    assert result["score"] == 0 and result["missed"]


def test_markdown_and_punctuation_are_ignored():
    text = "1. **Cannot connect to Wi-Fi.**\n   c. Ensure that your Wi-Fi router is 2.4GHz capable (5GHz is not supported)."
    lines = [
        "Cannot connect to Wi-Fi.",
        "Ensure that your Wi-Fi router is 2.4GHz capable (5GHz is not supported).",
    ]
    assert score(text, lines)["score"] == 1


def test_missing_line_lowers_recall():
    assert (
        score("Press the power button", ["Press the power button", "Solid blue"])[
            "score"
        ]
        == 0.5
    )


def test_cases_file_is_well_formed():
    cases = load_cases()
    assert {c["type"] for c in cases} == {"pdf", "web", "photo"}
    assert all(c["lines"] for c in cases)
