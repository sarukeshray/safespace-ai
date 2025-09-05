import pandas as pd
import os

def main():
    search_root = "data/PETA"
    output_csv_path = os.path.join(search_root, "labels.csv")

    print(f"Starting PETA dataset preparation with robust manual parser...")
    print(f"Searching for 'Label.txt' files inside '{search_root}'...")

    # This list will hold our clean data: ['path/to/image.png', 1]
    parsed_data = []
    
    for root, dirs, files in os.walk(search_root):
        if 'Label.txt' in files:
            label_file_path = os.path.join(root, 'Label.txt')
            print(f"  -> Found and processing: '{label_file_path}'")
            
            # --- THIS IS THE NEW MANUAL PARSER ---
            with open(label_file_path, 'r') as f:
                for line in f:
                    # Split the line by any whitespace
                    parts = line.strip().split()
                    
                    try:
                        # Make sure the line has enough columns to be valid
                        if len(parts) > 39:
                            image_id = int(parts[0])
                            # Column 39 is the 'personalMale' label
                            male_label = int(parts[39])
                            
                            # Construct the full relative path to the image
                            relative_dir = os.path.relpath(root, search_root)
                            image_path = os.path.join(relative_dir, f"{image_id:05d}.png").replace('\\', '/')
                            
                            # Add the clean data to our master list
                            parsed_data.append([image_path, male_label])
                    except (ValueError, IndexError):
                        # This will gracefully skip any line that is completely malformed
                        # (e.g., text where numbers are expected, or not enough columns)
                        print(f"    -> Skipping malformed line: {line.strip()}")
                        continue

    if not parsed_data:
        print(f"\nError: No valid data could be parsed! Please double-check your PETA folder.")
        return

    # Create the final DataFrame from our manually parsed list
    df_final = pd.DataFrame(parsed_data, columns=['image_file', 'gender_label'])

    df_final.to_csv(output_csv_path, index=False)
    print(f"\nSuccessfully created clean labels file at '{output_csv_path}'")
    print(f"Total images processed: {len(df_final)}")

if __name__ == "__main__":
    main()
    