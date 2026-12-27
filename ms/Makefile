PAPER = steer
INPUTS = $(PAPER).tex references.bib working-paper.sty working-paper-apsr.bst \
         $(wildcard ../tabs/*.tex) $(wildcard ../figs/*.pdf)

.PHONY: all clean watch

all: $(PAPER).pdf

$(PAPER).pdf: $(INPUTS)
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(PAPER).tex

watch:
	latexmk -pdf -pvc -interaction=nonstopmode $(PAPER).tex

clean:
	latexmk -C
	rm -f $(PAPER).bbl $(PAPER).blg
