from typing import Optional


def extract_namespaces(
    uri_to_namespaces: dict,
    namespaces_to_uri: dict,
    file_path: str,
    max_lines: Optional[int]=60
) -> None:
    with open(file_path, 'r', encoding='utf-8') as f:
        count = 0
        for line in f:
            if line.startswith('@prefix'):
                proc_line = line.replace('@prefix ', '').replace(' .\n', '').replace('<', '').replace('>', '')
                namespace, uri = proc_line.split(' ', 1)
                uri_to_namespaces[uri] = namespace
                namespaces_to_uri[namespace] = uri

            if count > max_lines:
                break
            count += 1
