import React, { useRef, useState } from "react";
import * as mobilenet from "@tensorflow-models/mobilenet";
import * as knnClassifier from "@tensorflow-models/knn-classifier";
import "@tensorflow/tfjs";
import WebcamFeed from "./webcapture";

export default function Trainer() {
  const webcamRef = useRef(null);
  const classifier = knnClassifier.create();
  const [net, setNet] = useState(null);
  const [status, setStatus] = useState("Loading MobileNet...");

  React.useEffect(() => {
    mobilenet.load().then(model => {
      setNet(model);
      setStatus("Model loaded!");
    });
  }, []);

  const addExample = async (label) => {
    const img = webcamRef.current.getScreenshot();
    const imageElement = new Image();
    imageElement.src = img;
    imageElement.onload = () => {
      const activation = net.infer(imageElement, "conv_preds");
      classifier.addExample(activation, label);
    };
  };

  const predict = async () => {
    const img = webcamRef.current.getScreenshot();
    const imageElement = new Image();
    imageElement.src = img;
    imageElement.onload = async () => {
      const activation = net.infer(imageElement, "conv_preds");
      const result = await classifier.predictClass(activation);
      alert(`Prediction: ${result.label} (${result.confidences[result.label] * 100}%)`);
    };
  };

  return (
    <div>
      <h3>{status}</h3>
      <WebcamFeed ref={webcamRef} />
      <div>
        <button onClick={() => addExample("Cat")}>Add Cat</button>
        <button onClick={() => addExample("Dog")}>Add Dog</button>
        <button onClick={predict}>Predict</button>
      </div>
    </div>
  );
}
