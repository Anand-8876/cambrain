import React, { useRef, useState } from "react";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
import "@tensorflow/tfjs";
import WebcamFeed from "./webcapture";

export default function Detector() {
  const webcamRef = useRef(null);
  const [predictions, setPredictions] = useState([]);

  const runDetection = async () => {
    const net = await cocoSsd.load();
    const img = webcamRef.current.getScreenshot();
    const imageElement = new Image();
    imageElement.src = img;

    imageElement.onload = async () => {
      const preds = await net.detect(imageElement);
      setPredictions(preds);
    };
  };

  return (
    <div>
      <WebcamFeed ref={webcamRef} />
      <button onClick={runDetection}>Detect</button>
      <ul>
        {predictions.map((p, i) => (
          <li key={i}>{p.class} - {(p.score * 100).toFixed(2)}%</li>
        ))}
      </ul>
    </div>
  );
}
