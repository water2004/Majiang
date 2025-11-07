REM filepath: /D:/Onedrive/文档/homework/Majiang/compile.bat
@echo off
python -m nuitka --standalone ^
    --enable-plugin=pyside6 ^
    --include-package=torch ^
    --include-package=numpy ^
    --include-package=PySide6 ^
    --windows-console-mode=disable ^
    --show-progress ^
    --output-dir=dist ^
    --mingw64 ^
    display.py
pause