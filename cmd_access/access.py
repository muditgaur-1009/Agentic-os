import ctypes
import sys
import os

def is_admin():
    """Check if the current process has administrator privileges"""
    try:
        return ctypes.windll.shell32.IsUserAnAdmin()
    except:
        return False

def run_as_admin():
    """Re-run the current script with administrator privileges"""
    if is_admin():
        # Code that requires admin privileges goes here
        print("Running with administrator privileges!")
        
        # Example: Creating a file in a protected directory
        try:
            with open("C:\\Windows\\test_admin_file.txt", "w") as f:
                f.write("This file was created with admin privileges")
            print("Successfully created file in protected directory")
        except Exception as e:
            print(f"Error: {e}")
        
        # Your actual code here
        input("Press Enter to exit...")
        
    else:
        # Re-run the program with admin rights
        print("Requesting administrator privileges...")
        ctypes.windll.shell32.ShellExecuteW(
            None, 
            "runas", 
            sys.executable, 
            " ".join(sys.argv), 
            None, 
            1
        )

if __name__ == "__main__":
    run_as_admin()