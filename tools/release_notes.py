#!/usr/bin/env python3
"""Prints the section of CHANGELOG.md for a tag such as v1.0.0."""
import re
import sys

version = sys.argv[1].lstrip("v")
with open("CHANGELOG.md", encoding="utf-8") as f:
    text = f.read()
found = re.search(rf"^## {re.escape(version)}\b[^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
if not found:
    sys.exit(f"CHANGELOG.md has no section for {version}")
print(found[1].strip())
