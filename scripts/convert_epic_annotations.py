# scripts/convert_epic_annotations.py
import pandas as pd
import json
import os

def convert_epic_annotations(csv_path, output_path, video_list):
    """Convert EPIC Kitchen CSV annotations to BMN JSON format"""
    
    # Load annotations
    df = pd.read_csv(csv_path)
    
    # Filter for your 5 videos
    df = df[df['video_id'].isin(video_list)]
    
    annotations = {}
    
    for video_id in video_list:
        video_df = df[df['video_id'] == video_id]
        
        if len(video_df) == 0:
            print(f"⚠️ No annotations found for {video_id}")
            continue
        
        # Get video duration (you might need to calculate this)
        # For now, using a placeholder
        duration = 300.0  # Replace with actual duration
        
        video_annotations = []
        
        for _, row in video_df.iterrows():
            # Convert timestamps to seconds if needed
            start_time = row['start_timestamp']  # Adjust if needed
            end_time = row['stop_timestamp']     # Adjust if needed
            
            annotation = {
                "segment": [start_time, end_time],
                "label": f"verb_{row['verb_class']}_noun_{row['noun_class']}"
            }
            video_annotations.append(annotation)
        
        annotations[video_id] = {
            "duration": duration,
            "annotations": video_annotations
        }
    
    # Save annotations
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print(f"✅ Converted annotations for {len(annotations)} videos")
    print(f"💾 Saved to {output_path}")

# Usage
video_list = ['P01_01', 'P01_02', 'P01_03', 'P01_04', 'P01_05']

# You'll need to get the actual EPIC Kitchen 100 annotation files
# convert_epic_annotations('EPIC_100_train.csv', 'data/epic_kitchens/annotations/train.json', video_list)

# Convert training annotations
# python scripts/convert_epic_annotations.py \
#     --csv_path data/epic_kitchens/annotations/EPIC_100_train.csv \
#     --output_path data/epic_kitchens/annotations/train.json \
#     --video_list P01_01 P01_02 P01_03

# # Convert validation annotations  
# python scripts/convert_epic_annotations.py \
#     --csv_path data/epic_kitchens/annotations/EPIC_100_validation.csv \
#     --output_path data/epic_kitchens/annotations/val.json \
#     --video_list P01_04 P01_05
