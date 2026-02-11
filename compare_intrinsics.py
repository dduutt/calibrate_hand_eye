from camera_interface import TycamInterface
import numpy as np
import sys

def compare():
    print("Initializing Camera Interface...")
    cam = TycamInterface()
    
    # This should be the XML loaded one
    xml_intrinsics = cam.get_intrinsic_matrix()
    xml_distortion = cam.get_distortion_coeffs()
    
    print("\n--- XML Loaded Parameters ---")
    print(f"Intrinsics:\n{xml_intrinsics}")
    print(f"Distortion:\n{xml_distortion}")

    print("\nOpening Camera to fetch SDK parameters...")
    if not cam.open():
        print("Failed to open camera! Cannot fetch SDK parameters.")
        return

    # Fetch directly from the SDK object stored in cam
    sdk_intrinsics = None
    sdk_distortion = None

    if cam.calib_color:
        try:
            # SDK returns a tuple or list usually
            raw_intr = cam.calib_color.Intrinsic()
            sdk_intrinsics = np.array(list(raw_intr)).reshape(3, 3)
            
            raw_dist = cam.calib_color.Distortion()
            sdk_distortion = np.array(list(raw_dist))
        except Exception as e:
            print(f"Error reading from SDK object: {e}")

    cam.close()

    print("\n--- SDK Loaded Parameters ---")
    if sdk_intrinsics is not None:
        print(f"Intrinsics:\n{sdk_intrinsics}")
    else:
        print("Intrinsics: None")
        
    if sdk_distortion is not None:
        print(f"Distortion:\n{sdk_distortion}")
    else:
        print("Distortion: None")

    print("\n--- Comparison (XML - SDK) ---")
    if sdk_intrinsics is not None:
        diff_intr = xml_intrinsics - sdk_intrinsics
        print(f"Intrinsics Difference:\n{diff_intr}")
        if np.allclose(xml_intrinsics, sdk_intrinsics, atol=1e-3):
            print(">> Intrinsics MATCH (within tolerance).")
        else:
            print(">> Intrinsics DO NOT MATCH.")
            
    if sdk_distortion is not None:
        # Note: XML might have more coefficients than SDK or vice versa
        # We compare common length
        len_common = min(len(xml_distortion), len(sdk_distortion))
        diff_dist = xml_distortion[:len_common] - sdk_distortion[:len_common]
        print(f"Distortion Difference (first {len_common} coeffs):\n{diff_dist}")
        
        if np.allclose(xml_distortion[:len_common], sdk_distortion[:len_common], atol=1e-4):
             print(">> Distortion MATCH (within tolerance).")
        else:
             print(">> Distortion DO NOT MATCH.")

if __name__ == "__main__":
    compare()