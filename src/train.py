import os
from roboflow import Roboflow
from ultralytics import YOLO

def main():
    # 環境変数からAPIキーを取得
    api_key = os.getenv("ROBOFLOW_API_KEY")
    workspace_id = os.getenv("ROBOFLOW_WORKSPACE")
    project_id = os.getenv("ROBOFLOW_PROJECT")
    # 1. Roboflowからデータセットをダウンロード
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace_id).project(project_id)
    version = project.version(1)
    dataset = version.download("yolo26")
    yaml_path = os.path.join(dataset.location, "data.yaml")

    # 2. YOLOモデルのロードと学習
    model = YOLO("yolov8m.pt") 

    print("--- Dockerコンテナ内で学習を開始します ---")
    model.train(
        data=yaml_path,
        epochs=100,
        imgsz=640,
        batch=32,       # つよつよGPUなら32〜64でぶん回す
        device=0,       # コンテナに割り当てた0番目のGPU
        workers=8       # ipc: hostを設定するので増やしても安全
    )

if __name__ == "__main__":
    main()