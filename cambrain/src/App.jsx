import Navbar from "./components/navbar";
import UploadImage from "./components/uploadimage";
import WebcamCapture from "./components/webcapture";
import ResultsCard from "./components/resulcard";
import { useState } from "react";
import * as mobilenet from "@tensorflow-models/mobilenet";

export default function App() {
  const [predictions, setPredictions] = useState([]);

  const handleImageUpload = async (file) => {
    const img = document.createElement("img");
    img.src = URL.createObjectURL(file);
    img.onload = async () => {
      const model = await mobilenet.load();
      const preds = await model.classify(img);
      setPredictions(preds);
    };
  };

  return (
    <div>
      <Navbar />
      <div className="p-6 grid gap-6 md:grid-cols-2">
        <UploadImage onImageUpload={handleImageUpload} />
        <WebcamCapture onCapture={(src) => console.log("Captured:", src)} />
      </div>
      <div className="p-6">
        <ResultsCard predictions={predictions} />
      </div>
    </div>
  );
}
