import cv2

img = cv2.imread("D:\Projects\OHRC\ch2_ohr_ncp_20210331T2033243734_b_brw_d18.png")
print(img.shape)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print(gray.shape)

cv2.imshow("Grey Scale Image", gray)
cv2.waitKey(0)
cv2.destroyAllWindows()

