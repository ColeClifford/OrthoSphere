PDFLATEX := $(shell command -v pdflatex || echo /Library/TeX/texbin/pdflatex)
BIBTEX   := $(shell command -v bibtex || echo /Library/TeX/texbin/bibtex)
PYTHON   := python3

TARGET   := main

.PHONY: all pdf sync figures clean distclean check

all: pdf sync

pdf: $(TARGET).pdf

sync: $(TARGET).pdf
	cp $(TARGET).pdf ../website/orthosphere_paper.pdf

$(TARGET).pdf: $(TARGET).tex sections/*.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)
	@if [ -f references.bib ]; then $(BIBTEX) $(TARGET) || true; fi
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(TARGET)

figures:
	$(PYTHON) scripts/make_figures.py

check: $(TARGET).pdf
	@echo "=== Checking for undefined references or citations ==="
	@! grep -E "LaTeX Warning: (Reference|Citation).*undefined" $(TARGET).log
	@echo "=== Page count ==="
	@pdfinfo $(TARGET).pdf 2>/dev/null | grep Pages || /Library/TeX/texbin/pdfinfo $(TARGET).pdf 2>/dev/null | grep Pages || true

clean:
	rm -f $(TARGET).aux $(TARGET).bbl $(TARGET).blg $(TARGET).log $(TARGET).out $(TARGET).toc $(TARGET).lof $(TARGET).lot $(TARGET).fls $(TARGET).fdb_latexmk

distclean: clean
	rm -f $(TARGET).pdf
