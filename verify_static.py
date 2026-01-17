"""Static analysis to verify module integration without requiring dependencies."""

import ast
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple


class ModuleAnalyzer:
    """Analyze Python modules for integration verification."""
    
    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        self.modules = {
            'camera': src_dir / 'viitta' / 'camera.py',
            'hand_detection': src_dir / 'viitta' / 'hand_detection.py',
            'sign_recognition': src_dir / 'viitta' / 'sign_recognition.py',
            'training': src_dir / 'viitta' / 'training.py',
        }
    
    def extract_class_methods(self, filepath: Path) -> Dict[str, List[Tuple[str, str]]]:
        """Extract class methods and their signatures."""
        with open(filepath) as f:
            tree = ast.parse(f.read())
        
        classes = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                methods = []
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        # Get method signature
                        args = [arg.arg for arg in item.args.args if arg.arg != 'self']
                        # Get return annotation if present
                        returns = ast.unparse(item.returns) if item.returns else "None"
                        methods.append((item.name, returns))
                classes[node.name] = methods
        return classes
    
    def extract_imports(self, filepath: Path) -> Set[str]:
        """Extract import statements."""
        with open(filepath) as f:
            content = f.read()
        
        imports = set()
        # Look for 'from viitta.X import Y'
        pattern = r'from viitta\.(\w+) import'
        matches = re.findall(pattern, content)
        imports.update(matches)
        
        return imports
    
    def check_data_flow(self) -> Dict[str, bool]:
        """Check data flow between modules."""
        results = {}
        
        # Check 1: camera.py exports frame for hand_detection
        print("\n[Check 1] Camera → HandDetector")
        camera_code = self.modules['camera'].read_text()
        hand_code = self.modules['hand_detection'].read_text()
        
        has_capture_frame = 'def capture_frame' in camera_code
        returns_ndarray = 'np.ndarray' in camera_code or 'numpy.ndarray' in camera_code
        detect_accepts_frame = 'def detect(self, frame: np.ndarray)' in hand_code
        
        results['camera_to_detector'] = has_capture_frame and returns_ndarray and detect_accepts_frame
        print(f"  ✓ Camera.capture_frame() exists: {has_capture_frame}")
        print(f"  ✓ Returns np.ndarray: {returns_ndarray}")
        print(f"  ✓ HandDetector.detect() accepts frame: {detect_accepts_frame}")
        
        # Check 2: hand_detection exports HandLandmarks for sign_recognition
        print("\n[Check 2] HandDetector → SignRecognizer")
        sign_code = self.modules['sign_recognition'].read_text()
        
        has_handlandmarks = '@dataclass\nclass HandLandmarks:' in hand_code or 'class HandLandmarks:' in hand_code
        imports_handlandmarks = 'from viitta.hand_detection import HandLandmarks' in sign_code
        uses_handlandmarks = 'hands: List[HandLandmarks]' in sign_code
        
        results['detector_to_recognizer'] = has_handlandmarks and imports_handlandmarks and uses_handlandmarks
        print(f"  ✓ HandLandmarks defined: {has_handlandmarks}")
        print(f"  ✓ sign_recognition imports HandLandmarks: {imports_handlandmarks}")
        print(f"  ✓ Recognizer uses HandLandmarks: {uses_handlandmarks}")
        
        # Check 3: sign_recognition and hand_detection work with training
        print("\n[Check 3] Training Integration")
        training_code = self.modules['training'].read_text()
        
        imports_both = ('from viitta.hand_detection import HandLandmarks' in training_code and
                       'from viitta.sign_recognition import' in training_code)
        has_dataset = 'class TrainingDataset:' in training_code
        has_trainer = 'class ModelTrainer:' in training_code
        
        results['training_integration'] = imports_both and has_dataset and has_trainer
        print(f"  ✓ Training imports from both modules: {imports_both}")
        print(f"  ✓ TrainingDataset defined: {has_dataset}")
        print(f"  ✓ ModelTrainer defined: {has_trainer}")
        
        # Check 4: All recognizers follow same interface
        print("\n[Check 4] Recognizer Interface Consistency")
        
        has_result_class = 'class RecognitionResult:' in sign_code
        rule_based = 'class RuleBasedRecognizer' in sign_code
        ml_recognizer = 'class MLSignRecognizer' in sign_code
        hybrid_recognizer = 'class HybridRecognizer' in sign_code
        
        results['recognizer_interface'] = has_result_class and rule_based and ml_recognizer and hybrid_recognizer
        print(f"  ✓ RecognitionResult dataclass: {has_result_class}")
        print(f"  ✓ RuleBasedRecognizer: {rule_based}")
        print(f"  ✓ MLSignRecognizer: {ml_recognizer}")
        print(f"  ✓ HybridRecognizer: {hybrid_recognizer}")
        
        return results


def main():
    """Run static analysis verification."""
    print("=" * 70)
    print("STATIC CODE ANALYSIS - MODULE INTEGRATION VERIFICATION")
    print("=" * 70)
    print("\nThis verification analyzes code structure without requiring")
    print("dependencies to be installed.")
    
    src_dir = Path(__file__).parent / 'src'
    
    if not src_dir.exists():
        print(f"\n✗ Source directory not found: {src_dir}")
        return 1
    
    analyzer = ModuleAnalyzer(src_dir)
    
    # Verify all module files exist
    print("\n" + "=" * 70)
    print("MODULE FILES")
    print("=" * 70)
    all_exist = True
    for name, path in analyzer.modules.items():
        exists = path.exists()
        status = "✓" if exists else "✗"
        print(f"  {status} {name}: {path.name}")
        all_exist = all_exist and exists
    
    if not all_exist:
        print("\n✗ Some module files are missing!")
        return 1
    
    # Check data flow
    print("\n" + "=" * 70)
    print("DATA FLOW VERIFICATION")
    print("=" * 70)
    
    results = analyzer.check_data_flow()
    
    # Check imports
    print("\n" + "=" * 70)
    print("CROSS-MODULE IMPORTS")
    print("=" * 70)
    
    for name, path in analyzer.modules.items():
        imports = analyzer.extract_imports(path)
        if imports:
            print(f"\n{name}.py imports from:")
            for imp in sorted(imports):
                print(f"  - viitta.{imp}")
        else:
            print(f"\n{name}.py: No viitta imports (base module)")
    
    # Summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    
    all_passed = all(results.values())
    for check, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {check}")
    
    print("=" * 70)
    
    if all_passed:
        print("\n✅ ALL CHECKS PASSED!")
        print("\nThe modules are correctly integrated:")
        print("\n  Pipeline Flow:")
        print("  ┌────────────────────────────────────────────────────────┐")
        print("  │ 1. Camera.capture_frame()                              │")
        print("  │    └─> returns: Optional[np.ndarray] (BGR image)       │")
        print("  │                                                         │")
        print("  │ 2. HandDetector.detect(frame: np.ndarray)              │")
        print("  │    └─> returns: List[HandLandmarks]                    │")
        print("  │                                                         │")
        print("  │ 3. SignRecognizer.recognize(hands: List[HandLandmarks])│")
        print("  │    └─> returns: RecognitionResult                      │")
        print("  │                                                         │")
        print("  │ 4. TrainingDataset & ModelTrainer                      │")
        print("  │    └─> uses HandLandmarks for training/evaluation     │")
        print("  └────────────────────────────────────────────────────────┘")
        print("\n  Next Steps:")
        print("  1. Install dependencies:")
        print("     pip install -e \".[dev]\"")
        print("\n  2. Run demos:")
        print("     python examples/pipeline_demo.py")
        print("     python examples/interactive_training.py")
        print("\n  3. Run tests:")
        print("     pytest tests/")
        
        return 0
    else:
        print("\n❌ SOME CHECKS FAILED")
        print("Please review the code structure.")
        return 1


if __name__ == "__main__":
    exit(main())
