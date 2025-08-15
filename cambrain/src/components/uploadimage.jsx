import { useState } from "react";

export default function UploadImage({ onImageUpload }) {
  const [preview, setPreview] = useState(null);

  const handleImage = (e) => {
    const file = e.target.files[0];
    if (file) {
      const url = URL.createObjectURL(file);
      setPreview(url);
      onImageUpload(file);
    }
  };

  return (
    <div className="bg-gray-800 p-6 rounded-lg shadow-md">
      <label className="block mb-4 text-lg font-semibold">Upload an Image</label>
      <input
        type="file"
        accept="image/*"
        onChange={handleImage}
        className="mb-4"
      />
      {preview && (
        <img src={preview} alt="Preview" className="mt-4 rounded-lg shadow-lg max-h-64" />
      )}
    </div>
  );
}
