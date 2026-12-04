#!/usr/bin/env python3
"""Check the repository's conservative GitHub math/Markdown subset (no dependencies).

This is a source check, not proof that GitHub rendered a formula. Inspect the
published/preview page too. --staged checks index contents for the commit hook.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path


def check(text):
    errors = []
    fence = None
    math = []
    table_columns = None
    for number, line in enumerate(text.splitlines(), 1):
        marker = re.match(r'^\s*(`{3,}|~{3,})(.*)$', line)
        if marker:
            if fence:
                if marker[1][0] == fence[0]:
                    if fence[1] == 'math':
                        math.append((start, '\n'.join(body)))
                    fence = None
            else:
                fence = (marker[1][0], marker[2].strip())
                start, body = number, []
            table_columns = None
            continue
        if fence:
            if fence[1] == 'math':
                body.append(line)
            continue
        for expression in re.findall(r'\$`([^`]+)`\$', line):
            math.append((number, expression))
        if line.lstrip().startswith('|'):
            columns = len(re.findall(r'(?<!\\)\|', line)) - 1
            if table_columns is not None and columns != table_columns:
                errors.append((number, 'table column count changed; escape literal pipes as \\| (even inside code/math)'))
            table_columns = columns
        else:
            table_columns = None
    if fence:
        errors.append((start, 'unclosed code/math fence'))
    for number, expression in math:
        if re.search(r'\\operatorname\b', expression):
            errors.append((number, 'GitHub rejects operatorname here; use mathrm for named functions'))
        if '<' in expression:
            errors.append((number, 'use \\lt instead of literal < in math'))
        if '$' in expression:
            errors.append((number, 'do not nest dollar delimiters in fenced/inline math'))
        depth = 0
        for match in re.finditer(r'\\[{}]|[{}]', expression):
            if match[0] == '{':
                depth += 1
            elif match[0] == '}':
                depth -= 1
                if depth < 0:
                    break
        if depth:
            errors.append((number, 'unbalanced TeX braces'))
        environments = []
        for match in re.finditer(r'\\(begin|end)\{([^}]+)\}', expression):
            kind, name = match.groups()
            if kind == 'begin':
                environments.append(name)
            elif not environments or environments.pop() != name:
                errors.append((number, 'unbalanced TeX environments'))
        if environments:
            errors.append((number, 'unbalanced TeX environments'))
    return errors


def self_test():
    bad = [r'\operatorname{BCE}(x)', r'\frac{1}{x', 't < t\u2032']
    for formula in bad:
        assert check('```math\n' + formula + '\n```'), formula
    assert check('| A | B |\n|---|---|\n| O(|R|) | x |')
    assert not check('| A | B |\n|---|---|\n| O(\\|R\\|) | x |')
    assert not check('```math\n\\mathrm{BCE}(b,y)=\\log(1+\\exp(b))-yb\n```')
    print('Documentation checker regression cases passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staged', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    command = ['git', 'ls-files', '-z']
    if not args.staged:
        command.extend(['--cached', '--others', '--exclude-standard'])
    files = subprocess.check_output(command, text=True).split('\0')
    total = failures = 0
    for name in files:
        if not name.endswith('.md'):
            continue
        if not args.staged and not Path(name).is_file():
            continue
        content = (subprocess.check_output(['git', 'show', ':' + name]).decode()
                   if args.staged else Path(name).read_text())
        total += 1
        for line, message in check(content):
            print(f'{name}:{line}: {message}')
            failures += 1
    print(f'Checked {total} Markdown files: {failures} errors.')
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
