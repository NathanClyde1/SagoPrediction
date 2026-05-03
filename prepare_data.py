import os
import shutil

# Source directories
BASE_PATH = r'C:\Users\User\Desktop\dataset\Dataset'
FOLDERS = {
    'flavoured': ['sago_combo'],
    'unflavoured': ['sago_medang_ori_bottle', 'sago_medang_ori_plastic']
}

# Target directory
TARGET_PATH = 'sago_dataset'

def prepare_data():
    if os.path.exists(TARGET_PATH):
        shutil.rmtree(TARGET_PATH)
    
    for label, sources in FOLDERS.items():
        label_path = os.path.join(TARGET_PATH, label)
        os.makedirs(label_path, exist_ok=True)
        
        for source in sources:
            source_path = os.path.join(BASE_PATH, source)
            if not os.path.exists(source_path):
                print(f"Warning: Source path {source_path} does not exist.")
                continue
            
            for filename in os.listdir(source_path):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    src_file = os.path.join(source_path, filename)
                    # Handle name collisions if multiple folders have same filenames
                    dst_file = os.path.join(label_path, f"{source}_{filename}")
                    shutil.copy2(src_file, dst_file)
                    print(f"Copied {filename} to {label}")

if __name__ == "__main__":
    prepare_data()
    print("Dataset preparation complete.")
