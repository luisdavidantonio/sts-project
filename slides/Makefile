SUBMISSION_PDF := ../submissions/sts-SohamChakraborty-LuisDavidLandichoAntonio.pdf

.PHONY: all clean

all: $(SUBMISSION_PDF)

$(SUBMISSION_PDF): main.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	cp main.pdf $(SUBMISSION_PDF)

clean:
	latexmk -C
	rm -f main.pdf
