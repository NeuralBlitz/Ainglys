from ai_hub.paper_generator import PaperGenerator

def test_explicit_abstract_is_rendered_once():
    paper=PaperGenerator()
    paper.add_section("Abstract","Distinct abstract content.")
    paper.add_section("Introduction","Introduction text.")
    latex=paper.generate_latex()
    assert latex.count("Distinct abstract content.")==1
    assert "\\section{Abstract}" not in latex
    assert "\\section{Introduction}" in latex
