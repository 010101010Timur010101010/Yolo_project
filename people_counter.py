import cv2
import numpy as np
from ultralytics import YOLO
import argparse
import os
from collections import defaultdict
import time

class PeopleCounter:
    def __init__(self, model_path='yolov8n.pt'):
        """
        Инициализация счётчика людей
        
        Args:
            model_path (str): Путь к модели YOLO
        """
        print("Загружаю модель YOLO...")
        self.model = YOLO(model_path)
        self.person_class_id = 0  # ID класса 'person' в COCO датасете
        
    def count_people_in_frame(self, frame):
        """
        Подсчёт людей в одном кадре
        
        Args:
            frame: Кадр видео
            
        Returns:
            tuple: (количество_людей, кадр_с_детекциями)
        """
        results = self.model(frame, verbose=False)
        
        people_count = 0
        annotated_frame = frame.copy()
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    
                    # Проверяем, что это человек и уверенность достаточна
                    if class_id == self.person_class_id and confidence > 0.5:
                        people_count += 1
                        
                        # Получаем координаты бокса
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        
                        # Рисуем прямоугольник вокруг человека
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Добавляем текст с уверенностью
                        label = f'Person: {confidence:.2f}'
                        cv2.putText(annotated_frame, label, (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return people_count, annotated_frame
    
    def process_video(self, video_path, output_path=None, show_video=True, save_stats=True):
        """
        Обработка видео и подсчёт людей
        
        Args:
            video_path (str): Путь к видео файлу
            output_path (str): Путь для сохранения обработанного видео
            show_video (bool): Показывать ли видео во время обработки
            save_stats (bool): Сохранять ли статистику в файл
        """
        # Открываем видео
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Ошибка: Не удалось открыть видео {video_path}")
            return {
                'total_frames': 0,
                'max_people': 0,
                'min_people': 0,
                'avg_people': 0,
                'processing_time': 0,
                'people_counts': []
            }
        
        # Получаем информацию о видео
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Обрабатываю видео: {video_path}")
        print(f"Параметры: {width}x{height}, {fps} FPS, {total_frames} кадров")
        
        # Настройка записи выходного видео
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = None
        if output_path:
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Статистика
        frame_count = 0
        people_counts = []
        max_people = 0
        min_people = float('inf')
        total_people_sum = 0
        
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Подсчитываем людей в кадре
            people_count, annotated_frame = self.count_people_in_frame(frame)
            people_counts.append(people_count)
            
            # Обновляем статистику
            max_people = max(max_people, people_count)
            min_people = min(min_people, people_count)
            total_people_sum += people_count
            
            # Добавляем информацию на кадр (английский текст для OpenCV)
            info_text = f'People: {people_count} | Frame: {frame_count}/{total_frames}'
            cv2.putText(annotated_frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Сохраняем кадр в выходное видео
            if out:
                out.write(annotated_frame)
            
            # Показываем видео
            if show_video:
                cv2.imshow('People Counter', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Остановлено пользователем")
                    break
            
            # Показываем прогресс
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"Прогресс: {progress:.1f}%")
        
        # Завершаем обработку
        processing_time = time.time() - start_time
        avg_people = total_people_sum / len(people_counts) if people_counts else 0
        
        # Закрываем ресурсы
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        # Выводим статистику
        print("\n" + "="*50)
        print("СТАТИСТИКА АНАЛИЗА")
        print("="*50)
        print(f"Обработано кадров: {frame_count}")
        print(f"Время обработки: {processing_time:.2f} секунд")
        print(f"Скорость: {frame_count/processing_time:.1f} FPS")
        print(f"Максимум людей в кадре: {max_people}")
        print(f"Минимум людей в кадре: {min_people if min_people != float('inf') else 0}")
        print(f"Среднее количество людей: {avg_people:.1f}")
        
        # Сохраняем статистику в файл
        if save_stats:
            stats_filename = f"stats_{os.path.basename(video_path)}.txt"
            with open(stats_filename, 'w', encoding='utf-8', errors='ignore') as f:
                f.write("СТАТИСТИКА АНАЛИЗА ВИДЕО\n")
                f.write("="*50 + "\n")
                f.write(f"Видео файл: {video_path}\n")
                f.write(f"Обработано кадров: {frame_count}\n")
                f.write(f"Время обработки: {processing_time:.2f} секунд\n")
                f.write(f"Скорость обработки: {frame_count/processing_time:.1f} FPS\n")
                f.write(f"Максимум людей в кадре: {max_people}\n")
                f.write(f"Минимум людей в кадре: {min_people if min_people != float('inf') else 0}\n")
                f.write(f"Среднее количество людей: {avg_people:.1f}\n\n")
                f.write("Количество людей по кадрам:\n")
                for i, count in enumerate(people_counts, 1):
                    f.write(f"Кадр {i}: {count} людей\n")
            
            print(f"Статистика сохранена в файл: {stats_filename}")
        
        return {
            'total_frames': frame_count,
            'max_people': max_people,
            'min_people': min_people if min_people != float('inf') else 0,
            'avg_people': avg_people,
            'processing_time': processing_time,
            'people_counts': people_counts
        }

def main():
    parser = argparse.ArgumentParser(description='Анализ и подсчёт людей на видео с помощью YOLO')
    parser.add_argument('video_path', help='Путь к видео файлу')
    parser.add_argument('--model', default='yolov8n.pt', help='Путь к модели YOLO (по умолчанию: yolov8n.pt)')
    parser.add_argument('--output', help='Путь для сохранения обработанного видео')
    parser.add_argument('--no-show', action='store_true', help='Не показывать видео во время обработки')
    parser.add_argument('--no-stats', action='store_true', help='Не сохранять статистику в файл')
    
    args = parser.parse_args()
    
    # Проверяем существование видео файла
    if not os.path.exists(args.video_path):
        print(f"Ошибка: Видео файл {args.video_path} не найден")
        return
    
    # Создаём счётчик людей
    counter = PeopleCounter(args.model)
    
    # Обрабатываем видео
    results = counter.process_video(
        video_path=args.video_path,
        output_path=args.output,
        show_video=not args.no_show,
        save_stats=not args.no_stats
    )
    
    print("\nАнализ завершён!")

if __name__ == "__main__":
    main() 