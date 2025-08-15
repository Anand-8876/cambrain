import Webcam from "react-webcam";

export default function WebcamCapture({ onCapture }) {
  const videoConstraints = { width: 320, height: 240, facingMode: "user" };

  return (
    <div className="bg-gray-800 p-6 rounded-lg shadow-md">
      <h2 className="text-lg font-semibold mb-4">Capture from Webcam</h2>
      <Webcam
        audio={false}
        height={240}
        screenshotFormat="image/jpeg"
        width={320}
        videoConstraints={videoConstraints}
      />
      <button
        onClick={() => {
          const imageSrc = document.querySelector("video").toDataURL("image/jpeg");
          onCapture(imageSrc);
        }}
        className="mt-4 px-4 py-2 bg-blue-500 hover:bg-blue-600 rounded"
      >
        Capture
      </button>
    </div>
  );
}
