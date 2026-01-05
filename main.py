"""
Course: CO4204 - Computer Vision and Image Processing
Index No. - 21/ENG/016
Name: B.Anchuthan
"""

import cv2
import numpy as np
import re
import glob
import os
import math

# Get the base directory path where this script is located
BASE_DIRECTORY = os.path.dirname(os.path.abspath(__file__))

# Define output folder paths for storing processed frames
RIGHT_LANE_OUTPUT_DIR = os.path.join(BASE_DIRECTORY, "Output", "Right")
LEFT_LANE_OUTPUT_DIR = os.path.join(BASE_DIRECTORY, "Output", "Left")

# Define input file path prefixes for loading video frames
RIGHT_VIDEO_FRAME_PREFIX = os.path.join(BASE_DIRECTORY, "TestVideo_1", "Right_")
LEFT_VIDEO_FRAME_PREFIX = os.path.join(BASE_DIRECTORY, "TestVideo_2", "Left_")


def identify_and_render_lane_lines(detected_lines, lane_coordinates, frame_image):
    # Clear any previously stored coordinates
    lane_coordinates.clear()
    
    # Initialize variables to track the longest line for each lane
    max_right_lane_length = 0
    max_left_lane_length = 0
    
    # Temporary storage for lane endpoints
    right_lane_x1, right_lane_x2 = 0, 0
    right_lane_y1, right_lane_y2 = 0, 0
    left_lane_x1, left_lane_x2 = 0, 0
    left_lane_y1, left_lane_y2 = 0, 0
    
    if detected_lines is not None:
        for line_segment in detected_lines:
            # Extract the four coordinate values from the line segment
            point1_x, point1_y, point2_x, point2_y = line_segment[0]
            
            # Skip vertical lines to avoid division by zero
            if point1_x != point2_x:
                # Calculate the slope of the line
                slope = (point1_y - point2_y) / (point1_x - point2_x)
                
                # Positive slope indicates the right lane boundary
                if slope > 0:
                    # Calculate the length of the line segment using Euclidean distance
                    segment_length = math.sqrt((point1_x - point2_x)**2 + (point1_y - point2_y)**2)
                    # Keep only the longest line segment for the right lane
                    if max_right_lane_length <= segment_length:
                        right_lane_x1 = point1_x
                        right_lane_x2 = point2_x
                        right_lane_y1 = point1_y
                        right_lane_y2 = point2_y
                        # Draw the right lane line in red color
                        cv2.line(frame_image, (point1_x, point1_y), (point2_x, point2_y), (0, 0, 255), 5)
                        max_right_lane_length = segment_length
                
                # Negative slope indicates the left lane boundary
                if slope < 0:
                    # Calculate the length of the line segment
                    segment_length = math.sqrt((point1_x - point2_x)**2 + (point1_y - point2_y)**2)
                    # Keep only the longest line segment for the left lane
                    if max_left_lane_length <= segment_length:
                        left_lane_x1 = point1_x
                        left_lane_x2 = point2_x
                        left_lane_y1 = point1_y
                        left_lane_y2 = point2_y
                        # Draw the left lane line in red color
                        cv2.line(frame_image, (point1_x, point1_y), (point2_x, point2_y), (0, 0, 255), 5)
                        max_left_lane_length = segment_length

        # Store all eight coordinate values for both lane lines
        lane_coordinates.extend([
            right_lane_x1, right_lane_y1, right_lane_x2, right_lane_y2,
            left_lane_x1, left_lane_y1, left_lane_x2, left_lane_y2
        ])


def calculate_vanishing_point(line1_point1, line1_point2, line2_point1, line2_point2):
    # Stack all four points into a single matrix
    stacked_points = np.vstack([line1_point1, line1_point2, line2_point1, line2_point2])
    
    # Convert to homogeneous coordinates by adding a column of ones
    homogeneous_coords = np.hstack((stacked_points, np.ones((4, 1))))
    
    # Get the first line equation using cross product
    first_line_eq = np.cross(homogeneous_coords[0], homogeneous_coords[1])
    # Get the second line equation using cross product
    second_line_eq = np.cross(homogeneous_coords[2], homogeneous_coords[3])
    
    # Find the intersection point of the two lines
    intersection_x, intersection_y, intersection_w = np.cross(first_line_eq, second_line_eq)
    
    # Return infinity if lines are parallel (w component equals zero)
    if intersection_w == 0:
        return (float('inf'), float('inf'))
    
    # Convert from homogeneous to Cartesian coordinates by dividing by w
    return (intersection_x / intersection_w, intersection_y / intersection_w)


def extend_lanes_to_vanishing_point(detected_lines, lane_coordinates, frame_image, vanishing_point):
    if detected_lines is not None:
        for line_segment in detected_lines:
            point1_x, point1_y, point2_x, point2_y = line_segment[0]
            
            # Check if this segment matches the stored right lane coordinates
            if (point1_x == lane_coordinates[0] and point1_y == lane_coordinates[1] and 
                point2_x == lane_coordinates[2] and point2_y == lane_coordinates[3]):
                # Extend the right lane line to the vanishing point
                cv2.line(frame_image, (point1_x, point1_y), 
                        (int(vanishing_point[0]), int(vanishing_point[1])), (0, 0, 255), 5)
            
            # Check if this segment matches the stored left lane coordinates
            if (point1_x == lane_coordinates[4] and point1_y == lane_coordinates[5] and 
                point2_x == lane_coordinates[6] and point2_y == lane_coordinates[7]):
                # Extend the left lane line to the vanishing point
                cv2.line(frame_image, (point1_x, point1_y), 
                        (int(vanishing_point[0]), int(vanishing_point[1])), (0, 0, 255), 5)

        # Draw a green circle to mark the vanishing point location
        cv2.circle(frame_image, (int(vanishing_point[0]), int(vanishing_point[1])), 10, (0, 255, 0), 3)


def extract_edge_pixels_from_center(source_image, result_image, num_rows, num_cols, 
                                     center_column, prev_white_row, prev_white_col):
    for row_idx in range(num_rows):
        # Flag to track if right edge pixel is already found in this row
        found_right_edge = False

        for col_idx in range(num_cols):
            # Get the intensity value of the current pixel
            pixel_intensity = source_image[row_idx, col_idx]

            # For columns left of center, track the rightmost white pixel
            if col_idx < center_column and pixel_intensity == 1:
                result_image[row_idx, col_idx] = 0
                # Update the last detected white pixel position
                prev_white_row = row_idx
                prev_white_col = col_idx

            # When reaching the center column, mark the last found left edge
            elif col_idx == center_column:
                result_image[prev_white_row, prev_white_col] = 1

            # For columns right of center, mark only the first white pixel
            elif col_idx > center_column and pixel_intensity == 1 and not found_right_edge:
                result_image[row_idx, col_idx] = 1
                found_right_edge = True
            else:
                # Set all other pixels to black
                result_image[row_idx, col_idx] = 0
    
    return result_image


def binarize_image(grayscale_image, background_value, num_rows, num_cols):
    for row_idx in range(num_rows):
        for col_idx in range(num_cols):
            # Set pixels matching background to 0, others to 1
            if grayscale_image[row_idx, col_idx] == background_value:
                grayscale_image[row_idx, col_idx] = 0
            else:
                grayscale_image[row_idx, col_idx] = 1

    return grayscale_image


def detect_lane_edge_pixels(edge_image):
    background_threshold = 0
    found_left_boundary = False
    found_right_boundary = False

    # Create a working copy of the input image
    working_image = edge_image.copy()
    image_dimensions = working_image.shape
    image_height = image_dimensions[0]
    image_width = image_dimensions[1]

    # Calculate the horizontal center of the image
    horizontal_center = (image_width / 2) + 1

    # Convert the edge image to binary format (0s and 1s)
    binary_image = binarize_image(working_image, background_threshold, image_height, image_width)
    
    # Variables to track lane boundary column positions
    left_boundary_col = 0
    right_boundary_inner_col = 0
    right_boundary_outer_col = 0
    
    # Scan from bottom to top to find the lane boundaries
    for row_offset in range(image_height):
        for col_idx in range(image_width):
            # Access pixels starting from the bottom row
            current_pixel = binary_image[image_height - row_offset - 1, col_idx]

            # Search for left lane boundary (left side of image center)
            if col_idx < horizontal_center - 1:
                if current_pixel == 1:
                    right_boundary_inner_col = col_idx
                    found_left_boundary = True

            # Search for right lane boundary (right side of image center)
            if col_idx > horizontal_center - 1:
                if current_pixel == 1:
                    right_boundary_outer_col = col_idx
                    found_right_boundary = True

        # Stop scanning once both lane boundaries are found
        if found_left_boundary and found_right_boundary:
            break

        # Handle case where only the right boundary is detected
        elif found_right_boundary and not found_left_boundary:
            break

        # Handle case where only the left boundary is detected
        elif not found_right_boundary and found_left_boundary:
            # Scan from the bottom-right corner to find the other boundary
            for row_offset_inner in range(image_height):
                for col_idx_rev in range(image_width):
                    current_pixel = binary_image[image_height - row_offset_inner - 1, 
                                                  image_width - col_idx_rev - 1]
                    if current_pixel == 1:
                        left_boundary_col = image_width - col_idx_rev - 1
                break
            break
        else:
            continue
    
    # Calculate the road center based on detected lane boundaries
    road_center_column = 0
    if found_left_boundary and found_right_boundary:
        # Both lanes found - center is midpoint between them
        road_width = right_boundary_outer_col - right_boundary_inner_col
        half_road_width = int(road_width / 2)
        road_center_column = int(right_boundary_inner_col + half_road_width)

    elif not found_left_boundary and found_right_boundary:
        # Only right lane found - estimate center from right boundary
        road_center_column = int((right_boundary_outer_col / 2) + 1)

    elif found_left_boundary and not found_right_boundary:
        # Only left lane found - estimate center from left boundary
        road_center_column = int((left_boundary_col / 2) + 1)

    # background_threshold = 0
    source_binary = binary_image.copy()
    output_binary = binary_image.copy()

    last_edge_row = 0
    last_edge_col = 0

    # Extract edge pixels relative to the calculated road center
    processed_edge_image = extract_edge_pixels_from_center(
        source_binary, output_binary, image_height, image_width, 
        road_center_column, last_edge_row, last_edge_col
    )

    background_threshold = 0

    # Scale binary values to visible intensity range (0 to 255)
    for row_idx in range(image_height):
        for col_idx in range(image_width):
            if processed_edge_image[row_idx, col_idx] > background_threshold:
                processed_edge_image[row_idx, col_idx] = 255
            else:
                processed_edge_image[row_idx, col_idx] = 0

    return processed_edge_image


def apply_sobel_edge_detection(color_image):
    # Convert the color image to grayscale
    grayscale_frame = cv2.cvtColor(color_image, cv2.COLOR_RGB2GRAY)
    
    # Apply Gaussian blur to reduce noise
    smoothed_frame = cv2.GaussianBlur(grayscale_frame, (3, 3), 0)
    
    # Apply Sobel operator to detect edges in both X and Y directions
    sobel_gradient = cv2.Sobel(smoothed_frame, cv2.CV_64F, dx=1, dy=1, ksize=3)
    
    # Take the absolute value to get the gradient magnitude
    gradient_magnitude_64f = np.absolute(sobel_gradient)
    
    # Convert from 64-bit float to 8-bit unsigned integer
    gradient_magnitude_8u = np.uint8(gradient_magnitude_64f)
    
    return gradient_magnitude_8u


def apply_region_of_interest_mask(input_image):
    image_dimensions = input_image.shape
    frame_height = image_dimensions[0]
    frame_width = image_dimensions[1]
    
    # Define the four corners of the trapezoidal region of interest
    roi_vertices = np.array([
        [0, frame_height],                    # Bottom-left corner
        [0, frame_height / 1.5],              # Top-left corner
        [frame_width, frame_height / 1.5],    # Top-right corner
        [frame_width, frame_height]           # Bottom-right corner
    ])
    
    # Create a black mask with same dimensions as input
    region_mask = np.zeros_like(input_image)

    # Get the number of color channels in the image
    color_channels = input_image.shape[2]

    # Create white fill color matching the number of channels
    fill_color = (255,) * color_channels

    # Fill the polygonal region with white color
    cv2.fillPoly(region_mask, np.int32([roi_vertices]), fill_color)

    # Apply the mask using bitwise AND to keep only the ROI
    roi_result = cv2.bitwise_and(input_image, region_mask)
    
    return roi_result


def compile_output_video(video_set_number):
    processed_frames = []
    
    # Regular expression pattern to extract numbers from filenames
    numeric_pattern = re.compile(r'(\d+)')

    def sort_by_frame_number(filepath):
        # Split the filepath by numeric parts for proper sorting
        path_segments = numeric_pattern.split(filepath)
        path_segments[1::2] = map(int, path_segments[1::2])
        return path_segments
    
    if video_set_number == 1:
        # Load and sort all frames from the right lane output directory
        for frame_path in sorted(glob.glob(RIGHT_LANE_OUTPUT_DIR + '/*.bmp'), key=sort_by_frame_number):
            frame_data = cv2.imread(frame_path)
            frame_height, frame_width, _ = frame_data.shape
            video_dimensions = (frame_width, frame_height)
            processed_frames.append(frame_data)

        # Create video writer for the right lane video
        video_writer = cv2.VideoWriter(
            os.path.join(BASE_DIRECTORY, 'Right.mp4'), 
            cv2.VideoWriter_fourcc(*'mp4v'), 
            15,  # Frames per second
            video_dimensions
        )
    
    elif video_set_number == 2:
        # Load and sort all frames from the left lane output directory
        for frame_path in sorted(glob.glob(LEFT_LANE_OUTPUT_DIR + '/*.bmp'), key=sort_by_frame_number):
            frame_data = cv2.imread(frame_path)
            frame_height, frame_width, _ = frame_data.shape
            video_dimensions = (frame_width, frame_height)
            processed_frames.append(frame_data)

        # Create video writer for the left lane video
        video_writer = cv2.VideoWriter(
            os.path.join(BASE_DIRECTORY, 'Left.mp4'), 
            cv2.VideoWriter_fourcc(*'mp4v'), 
            15,  # Frames per second
            video_dimensions
        )
    
    # Write each frame to the output video file
    for frame_index in range(len(processed_frames)):
        video_writer.write(processed_frames[frame_index])
    
    # Release the video writer to save the file
    video_writer.release()


def main():
    # List to store detected lane line coordinates
    detected_lane_coords = []
    
    # Process both video sets: index 0 = Right lane, index 1 = Left lane
    for video_set_idx in range(0, 2):
        # Process 100 frames for each video set
        for frame_number in range(0, 100):
            # Select the appropriate input path based on current video set
            if video_set_idx == 0:
                input_frame_path = RIGHT_VIDEO_FRAME_PREFIX + str(frame_number) + ".bmp"
            elif video_set_idx == 1:
                input_frame_path = LEFT_VIDEO_FRAME_PREFIX + str(frame_number) + ".bmp"

            # Load the original frame from disk
            original_frame = cv2.imread(input_frame_path)
            # Create a copy for processing
            processed_frame = np.copy(original_frame)

            # Apply region of interest mask to focus only on road area
            masked_frame = apply_region_of_interest_mask(processed_frame)

            # Apply Sobel edge detection to find edges
            edge_detected_frame = apply_sobel_edge_detection(masked_frame)

            # Convert the edge image to binary using a threshold value of 15
            _, binary_edge_image = cv2.threshold(edge_detected_frame, 15, 255, cv2.THRESH_BINARY)
            
            # Extract lane-specific edge pixels based on center line analysis
            lane_edges = detect_lane_edge_pixels(binary_edge_image)

            # Apply threshold again to clean up the edge pixels
            _, refined_binary = cv2.threshold(lane_edges, 15, 255, cv2.THRESH_BINARY)

            # Detect line segments using Probabilistic Hough Transform
            hough_lines = cv2.HoughLinesP(
                refined_binary, 
                rho=1,                   # Distance resolution in pixels
                theta=np.pi / 180,       # Angle resolution in radians
                threshold=20,            # Minimum votes required
                minLineLength=20,        # Minimum line length in pixels
                maxLineGap=200           # Maximum gap between line segments
            )

            # Identify the main lane lines and draw them on the frame
            identify_and_render_lane_lines(hough_lines, detected_lane_coords, processed_frame)

            # If both lanes are detected, calculate and draw vanishing point
            if len(detected_lane_coords) >= 8:
                # Calculate the intersection point of the two lane lines
                vanishing_pt = calculate_vanishing_point(
                    (detected_lane_coords[0], detected_lane_coords[1]),
                    (detected_lane_coords[2], detected_lane_coords[3]),
                    (detected_lane_coords[4], detected_lane_coords[5]),
                    (detected_lane_coords[6], detected_lane_coords[7])
                )
                # Extend lane lines to meet at the vanishing point
                extend_lanes_to_vanishing_point(hough_lines, detected_lane_coords, processed_frame, vanishing_pt)

            # Select output directory based on current video set
            if video_set_idx == 0:
                frame_output_dir = RIGHT_LANE_OUTPUT_DIR
            elif video_set_idx == 1:
                frame_output_dir = LEFT_LANE_OUTPUT_DIR
            
            # Print progress to console
            print(f"Processing frame: {frame_number}")
            
            # Save the processed frame to the output directory
            cv2.imwrite(os.path.join(frame_output_dir, str(frame_number) + ".bmp"), processed_frame)
            cv2.destroyAllWindows()
        
        # After processing all frames, compile them into a video file
        compile_output_video(video_set_idx + 1)


# Entry point - execute main function when script is run directly
if __name__ == "__main__":
    main()