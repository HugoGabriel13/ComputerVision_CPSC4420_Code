from ultralytics import YOLO
#python Yolo_training_pt1.py
print("YOLO import worked")

print("hello")
#this is the yolo_trainig_code
#using nanon model, smaller and faster

#model = YOLO("yolo11n-cls.pt")

#model = YOLO("/Users/macbook/Desktop/CPSC_4420/runs/classify/runs_bd3/sanity_check2/weights/best.pt")
model = YOLO("/Users/macbook/Desktop/CPSC_4420/runs/classify/runs_bd3/baseline_yolo11n_cls4/weights/best.pt")


model.train(
    data="BD3_selection_dataset",
    epochs=40,
    imgsz=224,
    batch=16,
    patience=10,
    device="cpu",
    project="runs_bd3",
    name="baseline_yolo11n_cls"
)

print("Training finished.")


#VIT reasoning, will learn that this is not an issue
#motion blur

#VIT for spatial inspection, theres a framework for electrical parts
#maybe make 1 for indoor defects, if

#send picture to VIT, what it is? give a risk score? minor crack -> not bad, major crack -> bad, algae -> X
#
