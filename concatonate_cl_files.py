import os

if __name__ == '__main__':
    # Go up one directory from the current working dir (which is build/)
    project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
    kernel_dir = os.path.join(project_root, 'src', 'kernel_files')
    output_file = os.path.join(kernel_dir, 'kernel.cl')

    os.makedirs(kernel_dir, exist_ok=True)

    with open(output_file, 'w') as out:
        for filename in sorted(os.listdir(kernel_dir)):
            file_path = os.path.join(kernel_dir, filename)
            if os.path.isfile(file_path) and filename.endswith('.cl') and filename != 'kernel.cl':
                with open(file_path, 'r') as f:
                    out.write(f.read())
                    out.write('\n')