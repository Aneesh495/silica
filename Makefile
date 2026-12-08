Aneesh495
silica
Repository navigation
Code
Issues
Pull requests
Agents
Actions
Projects
Wiki
Security and quality
Insights
Settings
silica
/

in
main

Edit

Preview
Indent mode

Indent size

Line wrap mode

Editing Makefile file contents
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
16
17
18
19
20
21
22
23
24
25
.PHONY: all build test bench clean check-dashes loc

BUILD_DIR ?= build

all: build

build:
	@cmake -B "$(BUILD_DIR)" -DCMAKE_BUILD_TYPE=Release
	@cmake --build "$(BUILD_DIR)" --parallel

test: build
	@cd "$(BUILD_DIR)" && ctest --output-on-failure

bench: build
	@"$(BUILD_DIR)/silica_bench"

check-dashes:
	@python3 scripts/verify_dashes.py

loc:
	@python3 scripts/count_loc.py

clean:
	@rm -rf -- "$(BUILD_DIR)"

Use Control + Shift + m to toggle the tab key moving focus. Alternatively, use esc then tab to move to the next interactive element on the page.
