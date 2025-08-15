export default function Navbar() {
  return (
    <nav className="bg-gray-800 p-4 shadow-lg flex justify-between items-center">
      <h1 className="text-2xl font-bold text-blue-400">CamBrain</h1>
      <div className="space-x-4">
        <a href="#detect" className="hover:text-blue-300">Detect</a>
        <a href="#train" className="hover:text-blue-300">Train</a>
        <a href="#about" className="hover:text-blue-300">About</a>
      </div>
    </nav>
  );
}
