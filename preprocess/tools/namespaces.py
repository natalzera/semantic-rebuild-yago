def extract_namespaces(file_path, max_lines=60):
    uri_to_namespaces = {}
    namespaces_to_uri = {}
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
    
    return uri_to_namespaces, namespaces_to_uri
