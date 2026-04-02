from ultralytics import YOLO

model = YOLO("/Users/macbook/Desktop/CPSC_4420/runs/classify/runs_bd3/baseline_yolo11n_cls4/weights/best.pt")
#/Users/macbook/Desktop/CPSC_4420/runs/classify/runs_bd3/baseline_yolo11n_cls/weights/best.pt

#/Users/macbook/Desktop/CPSC_4420/BD3_original/train/minor_crack/cls02_089.jpg

results = model.predict(
    source="/Users/macbook/Desktop/CPSC_4420/BD3_original/train/other_environment/Bedroom/bed_11.jpg",
    imgsz=224,
    device="cpu"
)

for r in results:
    probs = r.probs
    top1_idx = probs.top1
    #list of top 5 indices
    top5_idxs = probs.top5
    top2_idx = top5_idxs[1] if len(top5_idxs) > 1 else None
    
    top1_conf = probs.top1conf.item()
    top5_conf = probs.top5conf
    top2_conf = top5_conf[1].item() if len(top5_conf) > 1 else 0.0
    margin = top1_conf - top2_conf

    class_name = r.names[top1_idx]
    class_name2 = r.names[top2_idx]
    
    if top1_conf > 0.25 and top2_conf > 0.25:
        print(f"There might be 2 defects in the picture: {class_name} and {class_name2}")
        print("Top1 confidence:", round(top1_conf, 4))
        print("Top2 confidence:", round(top2_conf, 4))
    elif class_name == "other_environment":
            print("Final result: Ignore frame, environment / not useful")
    elif class_name == "no_defect":
            print("Final result: Wall detected, no defect")
    else:#add what defect is it
            print("Final result: Wall detected, possible defect")
            print("Predicted class:", class_name)

    # placeholder thresholds, tune them later
    if top1_conf < 0.80 or margin < 0.10:
        final_label = "note sure"
        print("Final label:", final_label)
    else:
        final_label = class_name
        print("Final label:", final_label)
    
    #print("Top1 confidence:", round(top1_conf, 4))
    #print("Top2 confidence:", round(top2_conf, 4))
    #print("Margin:", round(margin, 4))
    

    #if class_name == "plain":
        #print("Binary result: No issue")
    #else:
        #print("Binary result: Issue detected")
        
#some things to test, names    
#"/Users/macbook/Desktop/CPSC_4420/BD3_original/train/algae/cls00_002.jpg"
#/Users/macbook/Desktop/CPSC_4420/BD3_original/train/plain/cls04_002.jpg
#/Users/macbook/Desktop/CPSC_4420/BD3_original/train/minor_crack/cls02_089.jpg
#/Users/macbook/Desktop/CPSC_4420/BD3_original/train/stain/cls06_052.jpg
#/Users/macbook/Desktop/CPSC_4420/BD3_original/train/plain/cls04_047.jpg
#/Users/macbook/Desktop/CPSC_4420/damaged-wall-paint-860x493.jpg
#/Users/macbook/Desktop/CPSC_4420/water_bottle.jpg
#/Users/macbook/Desktop/CPSC_4420/CwA_003.webp