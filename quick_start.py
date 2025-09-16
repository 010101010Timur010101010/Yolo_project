"""
Быстрый запуск программы для анализа людей с веб-камеры
"""

import cv2
from people_counter import PeopleCounter

def webcam_demo():
    """
    Демонстрация работы с веб-камерой в реальном времени
    """
    print("Запуск анализа с веб-камеры...")
    print("Нажмите 'q' для выхода")
    
    # Создаём счётчик людей
    counter = PeopleCounter()
    
    # Открываем веб-камеру
    cap = cv2.VideoCapture(0)  # 0 - основная камера
    
    if not cap.isOpened():
        print("Ошибка: Не удалось открыть веб-камеру")
        return
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Не удалось получить кадр с камеры")
            break
        
        frame_count += 1
        
        # Анализируем каждый 3-й кадр для ускорения
        if frame_count % 3 == 0:
            people_count, annotated_frame = counter.count_people_in_frame(frame)
            
            # Добавляем информацию на кадр (английский текст для OpenCV)
            info_text = f'People count: {people_count}'
            cv2.putText(annotated_frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('People Counter - Webcam', annotated_frame)
        else:
            cv2.imshow('People Counter - Webcam', frame)
        
        # Выход по нажатию 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Анализ завершён!")

if __name__ == "__main__":
    webcam_demo() 