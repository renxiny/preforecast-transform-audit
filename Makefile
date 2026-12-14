.PHONY: all main supplement clean

all: main supplement

main:
	cd manuscript && latexmk -pdf main.tex

supplement:
	cd manuscript && latexmk -pdf supplement.tex

clean:
	cd manuscript && latexmk -C
